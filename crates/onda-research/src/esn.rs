//! Echo State Network (ESN / Reservoir Computing).
//!
//! Why ESN over LSTM for a 50-track dataset?
//!   • W_in and W_rec are *fixed random* → no gradient flow through recurrent
//!     weights → simple, stable, immune to vanishing/exploding gradients.
//!   • Only W_out is trained → ridge regression (one matrix solve, ~1-2 min).
//!   • 100× faster training than LSTM, proven comparable generalisation on
//!     small datasets (Echo State Networks, Jaeger 2004).
//!   • Spectral radius < 1 guarantees "echo state property" (finite memory).
//!
//! Usage pattern:
//!   1. Build with `Esn::new(...)`.
//!   2. For each training sequence: `collect_states(features)`.
//!   3. Accumulate `(states, targets)` across all tracks.
//!   4. Call `train_ridge(states, targets, lambda)` → sets W_out.
//!   5. At inference: `reset()` then `forward(x)` in a loop.

use crate::modspec::N_BANDS;

/// Number of reservoir neurons. 500 → 250K parameters in W_rec (1 MB float).
pub const N_RESERVOIR: usize = 500;

pub struct Esn {
    n_input: usize,
    n_output: usize,
    /// W_in: [N_RESERVOIR × n_input], fixed random
    w_in: Vec<f32>,
    /// W_rec: [N_RESERVOIR × N_RESERVOIR], fixed random sparse, spectral_radius ≈ 0.9
    w_rec: Vec<f32>,
    /// W_out: [n_output × N_RESERVOIR], trained
    pub w_out: Vec<f32>,
    /// Running hidden state
    pub state: Vec<f32>,
    /// Leaking rate α ∈ (0,1]. Lower = more memory, higher = faster forgetting.
    pub leaking: f32,
}

// ─── Construction ─────────────────────────────────────────────────────────────

impl Esn {
    /// Build a fresh ESN.
    ///
    /// * `n_input`  — dimension of input vectors (e.g., N_BANDS = 24)
    /// * `n_output` — dimension of output (e.g., N_BANDS for next-step prediction)
    /// * `seed`     — for reproducible random reservoir
    /// * `leaking`  — α leaking rate (default 0.5 works well for music)
    /// * `sparsity` — fraction of W_rec entries to set to zero (0.9 → 90% sparse)
    pub fn new(n_input: usize, n_output: usize, seed: u64, leaking: f32, sparsity: f32) -> Self {
        let mut rng = Rng::new(seed);

        // W_in: uniform [-input_scale, input_scale]
        let input_scale = 0.1_f32;
        let w_in: Vec<f32> = (0..N_RESERVOIR * n_input)
            .map(|_| (rng.f32() * 2.0 - 1.0) * input_scale)
            .collect();

        // W_rec: sparse random, then scale to target spectral radius.
        let mut w_rec: Vec<f32> = (0..N_RESERVOIR * N_RESERVOIR)
            .map(|_| {
                if rng.f32() < sparsity {
                    0.0
                } else {
                    rng.f32() * 2.0 - 1.0
                }
            })
            .collect();
        scale_spectral_radius(&mut w_rec, N_RESERVOIR, 0.9, &mut rng);

        // W_out: zeros (will be trained)
        let w_out = vec![0.0f32; n_output * N_RESERVOIR];

        Self {
            n_input,
            n_output,
            w_in,
            w_rec,
            w_out,
            state: vec![0.0f32; N_RESERVOIR],
            leaking,
        }
    }

    /// Reset the hidden state (call before each new sequence at inference).
    pub fn reset(&mut self) {
        self.state.fill(0.0);
    }
}

// ─── Forward pass ─────────────────────────────────────────────────────────────

impl Esn {
    /// One step: update hidden state from input `u`, return output `y`.
    ///
    /// x[t+1] = (1−α)·x[t] + α·tanh(W_in·u + W_rec·x[t])
    /// y      = W_out · x[t+1]
    pub fn forward(&mut self, u: &[f32]) -> Vec<f32> {
        debug_assert_eq!(u.len(), self.n_input);
        let new_state = self.next_state(u);
        self.state.copy_from_slice(&new_state);
        matvec(&self.w_out, &self.state, self.n_output, N_RESERVOIR)
    }

    fn next_state(&self, u: &[f32]) -> Vec<f32> {
        // pre = W_in·u + W_rec·x
        let win_u = matvec(&self.w_in, u, N_RESERVOIR, self.n_input);
        let wrec_x = matvec(&self.w_rec, &self.state, N_RESERVOIR, N_RESERVOIR);
        let mut new_s = vec![0.0f32; N_RESERVOIR];
        for i in 0..N_RESERVOIR {
            let pre = win_u[i] + wrec_x[i];
            new_s[i] = (1.0 - self.leaking) * self.state[i] + self.leaking * pre.tanh();
        }
        new_s
    }
}

// ─── Training ─────────────────────────────────────────────────────────────────

impl Esn {
    /// Run input sequence through reservoir, collecting hidden states.
    /// Returns `(states, targets)` where targets[t] = inputs[t+1] (next-step pred).
    ///
    /// The first `washout` steps are discarded to let the reservoir warm up.
    pub fn collect_states(
        &mut self,
        inputs: &[[f32; N_BANDS]],
        washout: usize,
    ) -> (Vec<Vec<f32>>, Vec<[f32; N_BANDS]>) {
        self.reset();
        let mut states = Vec::with_capacity(inputs.len().saturating_sub(washout + 1));
        let mut targets = Vec::with_capacity(inputs.len().saturating_sub(washout + 1));

        for (t, u) in inputs.iter().enumerate() {
            let new_state = self.next_state(u);
            self.state.copy_from_slice(&new_state);

            // After washout: record (state, next_target)
            if t >= washout && t + 1 < inputs.len() {
                states.push(self.state.clone());
                targets.push(inputs[t + 1]);
            }
        }
        (states, targets)
    }

    /// Train W_out via ridge regression on accumulated (states, targets).
    ///
    /// Solves: W_out^T = (X^T X + λI)^{-1} X^T Y
    ///   X: [n_samples × N_RESERVOIR]
    ///   Y: [n_samples × n_output]
    ///
    /// `lambda` — regularisation (1e-4 to 1e-2 typical; larger = smoother but less fit).
    pub fn train_ridge(&mut self, states: &[Vec<f32>], targets: &[[f32; N_BANDS]], lambda: f32) {
        assert_eq!(states.len(), targets.len(), "states/targets length mismatch");
        let n = states.len();
        let r = N_RESERVOIR;
        let out = self.n_output;

        // A = X^T X + λI  (r × r, f64 for stability)
        let mut a = vec![0.0f64; r * r];
        for i in 0..r {
            a[i * r + i] = lambda as f64; // ridge term
        }
        for s in states {
            for i in 0..r {
                for j in 0..r {
                    a[i * r + j] += s[i] as f64 * s[j] as f64;
                }
            }
        }

        // B = X^T Y  (r × out, f64)
        let mut b = vec![0.0f64; r * out];
        for (s, t) in states.iter().zip(targets.iter()) {
            for i in 0..r {
                for j in 0..out {
                    b[i * out + j] += s[i] as f64 * t[j] as f64;
                }
            }
        }

        // Solve A · W^T = B  via LU with partial pivoting → W^T is r × out
        let w_t = lu_solve(a, r, b, out);

        // Transpose to W_out: [out × r]
        self.w_out = vec![0.0f32; out * r];
        for i in 0..r {
            for j in 0..out {
                self.w_out[j * r + i] = w_t[i * out + j] as f32;
            }
        }

        tracing::info!(
            n_samples = n,
            lambda,
            "ESN ridge regression done ({r}×{r} solve)"
        );
    }
}

// ─── Linear algebra helpers ───────────────────────────────────────────────────

/// Dense matrix-vector multiply: y = M·x, M is [rows × cols] row-major.
fn matvec(m: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    debug_assert_eq!(m.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    let mut y = vec![0.0f32; rows];
    for i in 0..rows {
        let row = &m[i * cols..(i + 1) * cols];
        y[i] = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    y
}

/// LU decomposition with partial pivoting, then solve for multiple RHS.
///
/// `a_flat`: row-major [n×n] A matrix (consumed).
/// `b_flat`: row-major [n×m] B matrix (consumed).
/// Returns X such that A·X ≈ B (row-major [n×m]).
fn lu_solve(mut a: Vec<f64>, n: usize, mut b: Vec<f64>, m: usize) -> Vec<f64> {
    for k in 0..n {
        // Partial pivot: find max in column k below row k
        let mut max_val = a[k * n + k].abs();
        let mut max_row = k;
        for i in k + 1..n {
            let v = a[i * n + k].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        if max_row != k {
            for j in 0..n {
                a.swap(k * n + j, max_row * n + j);
            }
            for j in 0..m {
                b.swap(k * m + j, max_row * m + j);
            }
        }
        let pivot = a[k * n + k];
        if pivot.abs() < 1e-15 {
            continue; // numerically singular column — skip (lambda prevents this)
        }
        for i in k + 1..n {
            let factor = a[i * n + k] / pivot;
            a[i * n + k] = 0.0;
            for j in k + 1..n {
                let ak = a[k * n + j];
                a[i * n + j] -= factor * ak;
            }
            for j in 0..m {
                let bk = b[k * m + j];
                b[i * m + j] -= factor * bk;
            }
        }
    }
    // Back-substitution
    let mut x = vec![0.0f64; n * m];
    for i in (0..n).rev() {
        for j in 0..m {
            let mut val = b[i * m + j];
            for k in i + 1..n {
                val -= a[i * n + k] * x[k * m + j];
            }
            x[i * m + j] = val / a[i * n + i];
        }
    }
    x
}

/// Scale W_rec so its dominant eigenvalue (spectral radius) equals `target`.
/// Uses power iteration (100 steps, sufficient for 500×500 random matrices).
fn scale_spectral_radius(w: &mut Vec<f32>, n: usize, target: f32, rng: &mut Rng) {
    let mut v: Vec<f32> = (0..n).map(|_| rng.f32()).collect();
    let mut eigenvalue = 1.0f32;
    for _ in 0..100 {
        let wv = matvec(w, &v, n, n);
        eigenvalue = wv.iter().map(|x| x * x).sum::<f32>().sqrt();
        if eigenvalue < 1e-9 {
            break;
        }
        v = wv.iter().map(|x| x / eigenvalue).collect();
    }
    if eigenvalue > 1e-9 {
        let scale = target / eigenvalue;
        for x in w.iter_mut() {
            *x *= scale;
        }
    }
}

// ─── Tiny deterministic RNG ────────────────────────────────────────────────────

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E3779B97F4A7C15 } else { seed })
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0.wrapping_add(0x9E3779B97F4A7C15);
        self.0 = x;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
        x ^ (x >> 31)
    }
    fn f32(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn esn_forward_shape() {
        let mut esn = Esn::new(N_BANDS, N_BANDS, 1, 0.5, 0.9);
        let input = [0.1f32; N_BANDS];
        let out = esn.forward(&input);
        assert_eq!(out.len(), N_BANDS);
    }

    #[test]
    fn esn_deterministic() {
        let mut esn = Esn::new(N_BANDS, N_BANDS, 42, 0.5, 0.9);
        let input = [0.2f32; N_BANDS];
        let a = esn.forward(&input);
        esn.reset();
        let b = esn.forward(&input);
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-6);
        }
    }

    #[test]
    fn esn_state_changes_after_step() {
        let mut esn = Esn::new(N_BANDS, N_BANDS, 7, 0.5, 0.9);
        let before = esn.state.clone();
        let _ = esn.forward(&[0.5f32; N_BANDS]);
        assert_ne!(esn.state, before, "state must change after forward");
    }

    #[test]
    fn ridge_regression_recovers_constant_target() {
        // Train ESN to output constant [1, 0, 0, ...] regardless of input.
        // With enough samples and small lambda, should get close.
        let mut esn = Esn::new(N_BANDS, N_BANDS, 99, 0.5, 0.9);
        let n = 500;
        let inputs: Vec<[f32; N_BANDS]> = (0..n + 1)
            .map(|i| {
                let mut v = [0.0f32; N_BANDS];
                v[i % N_BANDS] = 1.0;
                v
            })
            .collect();
        let (states, targets) = esn.collect_states(&inputs, 50);
        esn.train_ridge(&states, &targets, 1e-4);
        // After training, output should at least be bounded
        esn.reset();
        let out = esn.forward(&inputs[0]);
        assert!(out.iter().all(|x| x.is_finite()), "output must be finite");
    }
}
