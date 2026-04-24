//! HIP GPU dispatch + Rayon CPU fallback for harmonic synthesis.
//!
//! `render_sequence_gpu()` → tries GPU (if hip_available cfg is set), falls
//! back to Rayon parallel CPU if the kernel fails or HIP isn't compiled in.
//!
//! The CPU path mirrors the kernel exactly: one Rayon task per output sample,
//! accumulating over (step, voice, partial) — same arithmetic, same result.

use crate::harmonic::{VoiceTables, BESSEL_RATIOS};
use crate::kuramoto::N_VOICES;

pub const MAX_PARTIALS: usize = 20;

// ─── FFI declaration ──────────────────────────────────────────────────────────

#[cfg(hip_available)]
unsafe extern "C" {
    fn hip_harmonic_synth(
        output: *mut f32,
        n_samples: i32,
        freqs: *const f32,
        amps: *const f32,
        decays: *const f32,
        n_partials: *const i32,
        hit_amps: *const f32,
        step_starts: *const i32,
        n_steps: i32,
        sample_rate: f32,
    ) -> i32;
}

// ─── Public render entry point ────────────────────────────────────────────────

/// Render harmonic synthesis on GPU (if available) else parallel CPU.
///
/// Returns peak-normalized mono f32 audio.
///
/// # Arguments
/// * `tables`       — voice frequency/amplitude/decay tables from `HarmonicSynth::voice_tables()`
/// * `hit_amps`     — flat `[n_steps × N_VOICES]` Kuramoto amplitude array
/// * `step_starts`  — sample offset where each 16th-note step begins
/// * `n_samples`    — total output buffer length
/// * `sample_rate`  — in Hz
/// * `hit_threshold`— minimum amplitude to trigger a voice (default 0.25)
pub fn render_sequence_gpu(
    tables: &VoiceTables,
    hit_amps: &[f32],
    step_starts: &[i32],
    n_samples: usize,
    sample_rate: f32,
    hit_threshold: f32,
) -> Vec<f32> {
    #[cfg(hip_available)]
    {
        let mut output = vec![0.0f32; n_samples];
        let result = unsafe {
            hip_harmonic_synth(
                output.as_mut_ptr(),
                n_samples as i32,
                tables.freqs.as_ptr(),
                tables.amps.as_ptr(),
                tables.decays.as_ptr(),
                tables.n_partials.as_ptr(),
                hit_amps.as_ptr(),
                step_starts.as_ptr(),
                step_starts.len() as i32,
                sample_rate,
            )
        };
        if result == 0 {
            return output; // GPU path succeeded
        }
        eprintln!("HIP kernel failed (code {result}), falling back to CPU");
    }

    render_sequence_cpu(tables, hit_amps, step_starts, n_samples, sample_rate, hit_threshold)
}

// ─── Rayon CPU fallback ───────────────────────────────────────────────────────

pub fn render_sequence_cpu(
    tables: &VoiceTables,
    hit_amps: &[f32],
    step_starts: &[i32],
    n_samples: usize,
    sample_rate: f32,
    hit_threshold: f32,
) -> Vec<f32> {
    use rayon::prelude::*;
    use std::f32::consts::TAU;

    let inv_sr = 1.0 / sample_rate;

    // Each sample computed independently — mirrors the GPU kernel exactly.
    let mut output: Vec<f32> = (0..n_samples)
        .into_par_iter()
        .map(|t| {
            let mut acc = 0.0f32;

            for (s, &start) in step_starts.iter().enumerate() {
                if (t as i32) < start { continue; }
                let local_t = (t as i32 - start) as f32 * inv_sr;

                for v in 0..N_VOICES {
                    let ha = hit_amps[s * N_VOICES + v];
                    if ha < hit_threshold { continue; }

                    let np = tables.n_partials[v] as usize;
                    for p in 0..np {
                        let f = tables.freqs [v * MAX_PARTIALS + p];
                        let a = tables.amps  [v * MAX_PARTIALS + p];
                        let d = tables.decays[v * MAX_PARTIALS + p];
                        if f <= 0.0 { break; }
                        if local_t > 5.0 * d { continue; }
                        acc += ha * a * (-local_t / d).exp() * (TAU * f * local_t).sin();
                    }
                }
            }
            acc
        })
        .collect();

    // Peak normalize
    let peak = output.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if peak > 1e-6 {
        output.iter_mut().for_each(|s| *s /= peak);
    }
    output
}

// ─── Timing helper ───────────────────────────────────────────────────────────

/// Benchmark the synthesis: returns (duration_ms, path_used).
pub fn bench_render(
    tables: &VoiceTables,
    hit_amps: &[f32],
    step_starts: &[i32],
    n_samples: usize,
    sample_rate: f32,
) -> (f64, &'static str) {
    let t0 = std::time::Instant::now();

    #[cfg(hip_available)]
    {
        let mut output = vec![0.0f32; n_samples];
        let result = unsafe {
            hip_harmonic_synth(
                output.as_mut_ptr(),
                n_samples as i32,
                tables.freqs.as_ptr(),
                tables.amps.as_ptr(),
                tables.decays.as_ptr(),
                tables.n_partials.as_ptr(),
                hit_amps.as_ptr(),
                step_starts.as_ptr(),
                step_starts.len() as i32,
                sample_rate,
            )
        };
        if result == 0 {
            return (t0.elapsed().as_secs_f64() * 1000.0, "GPU (gfx1031)");
        }
    }

    render_sequence_cpu(tables, hit_amps, step_starts, n_samples, sample_rate, 0.25);
    (t0.elapsed().as_secs_f64() * 1000.0, "CPU (Rayon)")
}
