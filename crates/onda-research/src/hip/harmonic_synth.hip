// harmonic_synth.hip — Additive synthesis kernel for AMD RDNA2 (gfx1031).
//
// Thread model: one thread per output sample.
// Each thread t accumulates contributions from all (step, voice, partial) combos.
//
// Why this layout?
//   - Output writes are perfectly coalesced (thread t → output[t]).
//   - Inner loop variables (step, voice, partial) are broadcast-uniform across
//     a Wave32 wavefront → no divergence, no bank conflicts.
//   - Voice tables fit in L1 cache (< 4KB) → effectively free after first access.
//   - No atomics anywhere.
//
// RDNA2 tuning:
//   - Block size 256 = 8 × Wave32 → full occupancy per CU.
//   - expf / sinf use HW transcendental units (4 clocks each on gfx1031).
//   - Early-exit on local_t > 5×decay prunes dead iterations cheaply.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#define MAX_VOICES          4
#define MAX_PARTIALS        20
#define MAX_STEPS           512
#define HIT_THRESHOLD       0.25f
#define BLOCK_SIZE          256

// ─── Kernel ──────────────────────────────────────────────────────────────────

__global__
__launch_bounds__(BLOCK_SIZE)
void additive_synth_kernel(
    float* __restrict__       output,        // [n_samples]
    int                       n_samples,
    // Voice tables — same for every step, broadcast-uniform per wavefront
    const float* __restrict__ freqs,         // [MAX_VOICES × MAX_PARTIALS]
    const float* __restrict__ amps,
    const float* __restrict__ decays,
    const int*   __restrict__ n_partials,    // [MAX_VOICES]
    // Per-step data
    const float* __restrict__ hit_amps,      // [n_steps × MAX_VOICES]
    const int*   __restrict__ step_starts,   // sample index where each 16th-note starts
    int                       n_steps,
    float                     inv_sr          // 1.0 / sample_rate, precomputed
) {
    // Load voice tables into LDS (shared memory) — 3 × MAX_VOICES × MAX_PARTIALS × 4B = 960B
    __shared__ float s_freqs [MAX_VOICES][MAX_PARTIALS];
    __shared__ float s_amps  [MAX_VOICES][MAX_PARTIALS];
    __shared__ float s_decays[MAX_VOICES][MAX_PARTIALS];
    __shared__ int   s_np    [MAX_VOICES];

    // Cooperatively fill shared memory — first MAX_VOICES×MAX_PARTIALS threads load
    const int flat = threadIdx.x;
    if (flat < MAX_VOICES * MAX_PARTIALS) {
        int v = flat / MAX_PARTIALS;
        int p = flat % MAX_PARTIALS;
        s_freqs [v][p] = freqs [v * MAX_PARTIALS + p];
        s_amps  [v][p] = amps  [v * MAX_PARTIALS + p];
        s_decays[v][p] = decays[v * MAX_PARTIALS + p];
    }
    if (flat < MAX_VOICES) {
        s_np[flat] = n_partials[flat];
    }
    __syncthreads();

    const int t = (int)(blockIdx.x * BLOCK_SIZE) + (int)threadIdx.x;
    if (t >= n_samples) return;

    float acc = 0.0f;

    for (int s = 0; s < n_steps; s++) {
        const int start = step_starts[s];
        if (t < start) continue;

        const float local_t = (t - start) * inv_sr;

        for (int v = 0; v < MAX_VOICES; v++) {
            const float ha = hit_amps[s * MAX_VOICES + v];
            if (ha < HIT_THRESHOLD) continue;

            const int np = s_np[v];
            for (int p = 0; p < np; p++) {
                const float f = s_freqs [v][p];
                const float a = s_amps  [v][p];
                const float d = s_decays[v][p];

                if (f <= 0.0f) break;
                // Skip once signal has decayed to < 0.7% (e^{-5} = 0.0067)
                if (local_t > 5.0f * d) continue;

                acc += ha * a * expf(-local_t / d) * sinf(6.28318530f * f * local_t);
            }
        }
    }

    output[t] = acc;
}

// ─── Peak normalization pass ──────────────────────────────────────────────────
// Two-kernel approach: first reduce to find peak, then scale.

__global__ void find_peak_kernel(
    const float* __restrict__ input,
    float*       __restrict__ block_peaks,
    int                       n
) {
    __shared__ float smem[BLOCK_SIZE];
    int idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    smem[threadIdx.x] = (idx < n) ? fabsf(input[idx]) : 0.0f;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) block_peaks[blockIdx.x] = smem[0];
}

__global__ void normalize_kernel(float* buf, int n, float inv_peak) {
    int idx = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if (idx < n) buf[idx] *= inv_peak;
}

// ─── Host-side C interface for Rust FFI ──────────────────────────────────────

extern "C" {

// Returns 0 on success, -1 on HIP error.
// All pointer arguments are host pointers; this function manages device memory.
int hip_harmonic_synth(
    float*       h_output,       // pre-allocated host buffer, n_samples floats
    int          n_samples,
    const float* h_freqs,        // [MAX_VOICES × MAX_PARTIALS]
    const float* h_amps,
    const float* h_decays,
    const int*   h_n_partials,   // [MAX_VOICES]
    const float* h_hit_amps,     // [n_steps × MAX_VOICES]
    const int*   h_step_starts,  // [n_steps]
    int          n_steps,
    float        sample_rate
) {
    const size_t out_sz      = n_samples * sizeof(float);
    const size_t table_sz    = MAX_VOICES * MAX_PARTIALS * sizeof(float);
    const size_t np_sz       = MAX_VOICES * sizeof(int);
    const size_t ha_sz       = n_steps * MAX_VOICES * sizeof(float);
    const size_t ss_sz       = n_steps * sizeof(int);

    float *d_out, *d_freqs, *d_amps, *d_decays, *d_ha;
    int   *d_np, *d_ss;

    #define HIP_CHECK(x) if ((x) != hipSuccess) return -1;

    HIP_CHECK(hipMalloc(&d_out,   out_sz));
    HIP_CHECK(hipMalloc(&d_freqs, table_sz));
    HIP_CHECK(hipMalloc(&d_amps,  table_sz));
    HIP_CHECK(hipMalloc(&d_decays,table_sz));
    HIP_CHECK(hipMalloc(&d_np,    np_sz));
    HIP_CHECK(hipMalloc(&d_ha,    ha_sz));
    HIP_CHECK(hipMalloc(&d_ss,    ss_sz));

    HIP_CHECK(hipMemset(d_out, 0, out_sz));
    HIP_CHECK(hipMemcpy(d_freqs,  h_freqs,       table_sz, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_amps,   h_amps,        table_sz, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_decays, h_decays,      table_sz, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_np,     h_n_partials,  np_sz,    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ha,     h_hit_amps,    ha_sz,    hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ss,     h_step_starts, ss_sz,    hipMemcpyHostToDevice));

    // Synthesis kernel
    const int grid = (n_samples + BLOCK_SIZE - 1) / BLOCK_SIZE;
    hipLaunchKernelGGL(additive_synth_kernel, grid, BLOCK_SIZE, 0, 0,
        d_out, n_samples, d_freqs, d_amps, d_decays, d_np,
        d_ha, d_ss, n_steps, 1.0f / sample_rate);

    // Peak normalization
    const int n_blocks = grid;
    float* d_peaks;
    HIP_CHECK(hipMalloc(&d_peaks, n_blocks * sizeof(float)));
    hipLaunchKernelGGL(find_peak_kernel, n_blocks, BLOCK_SIZE, 0, 0, d_out, d_peaks, n_samples);

    // Reduce block peaks on CPU (n_blocks is small)
    std::vector<float> h_peaks(n_blocks);
    (void)hipMemcpy(h_peaks.data(), d_peaks, n_blocks * sizeof(float), hipMemcpyDeviceToHost);
    float peak = 0.0f;
    for (float v : h_peaks) peak = fmaxf(peak, v);
    (void)hipFree(d_peaks);

    if (peak > 1e-6f) {
        hipLaunchKernelGGL(normalize_kernel, grid, BLOCK_SIZE, 0, 0,
            d_out, n_samples, 1.0f / peak);
    }

    HIP_CHECK(hipMemcpy(h_output, d_out, out_sz, hipMemcpyDeviceToHost));

    (void)hipFree(d_out);
    (void)hipFree(d_freqs); (void)hipFree(d_amps); (void)hipFree(d_decays);
    (void)hipFree(d_np); (void)hipFree(d_ha); (void)hipFree(d_ss);

    return (hipGetLastError() == hipSuccess) ? 0 : -1;

    #undef HIP_CHECK
}

// Query peak GPU throughput: returns ~TFLOPS for the synthesis task.
// Useful for benchmarking and logging.
float hip_synth_tflops(int n_samples, int n_steps, int total_partials) {
    // Each sample does: n_steps × total_partials × ~8 FLOPs (exp+sin+mul+add)
    double flops = (double)n_samples * n_steps * total_partials * 8.0;
    return (float)(flops * 1e-12); // report as TFLOPS for the full render
}

} // extern "C"
