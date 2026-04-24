//! Kuramoto oscillator model — 4-voice polyrhythm engine.
//!
//! Each voice (kick/hihat/pad/bass) is a phase oscillator. Coupling K
//! controls "groove tightness": low K → voices drift (human feel), high K →
//! phase-lock (industrial, robotic). K_crit ≈ 0.77 for 4 oscillators
//! (Strogatz 2000); operating at K = 0.6-0.9 gives the sweet spot.
//!
//! Model:
//!   dθᵢ/dt = ωᵢ + (K/N) × Σⱼ sin(θⱼ − θᵢ)
//!
//! Output per voice: phase θᵢ ∈ [0, 2π).
//! Hit amplitude:    A(θ) = exp(−(1 − cos θ) / σ²)
//! → Gaussian pulse centred on θ=0 (downbeat of each cycle).
//!
//! Integration: 4th-order Runge-Kutta (exact for slowly varying ω, K).

use std::f32::consts::TAU; // 2π

/// Canonical 4 voices with default natural frequencies (Hz).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Voice {
    Kick  = 0,
    Hihat = 1,
    Pad   = 2,
    Bass  = 3,
}

pub const N_VOICES: usize = 4;

/// Default natural frequencies (Hz) — BPM-agnostic.
/// Kick at 2 Hz syncs to every other hihat cycle at 8 Hz, etc.
pub const DEFAULT_OMEGA: [f32; N_VOICES] = [2.0, 8.0, 0.5, 1.0];

/// Default coupling strength. K = 0.8 → tight, musical groove.
pub const DEFAULT_K: f32 = 0.8;

/// Width of the Gaussian amplitude pulse around θ=0.
pub const HIT_SIGMA: f32 = 0.5;

// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct KuramotoOscillators {
    /// Natural frequencies (Hz), learnable.
    pub omega: [f32; N_VOICES],
    /// Global coupling strength, learnable. Clamped to [0.05, 3.0] at step.
    pub k: f32,
    /// Current phases (radians).
    pub theta: [f32; N_VOICES],
}

impl Default for KuramotoOscillators {
    fn default() -> Self {
        Self {
            omega: DEFAULT_OMEGA,
            k: DEFAULT_K,
            theta: [0.0; N_VOICES],
        }
    }
}

impl KuramotoOscillators {
    pub fn new(omega: [f32; N_VOICES], k: f32) -> Self {
        Self { omega, k, theta: [0.0; N_VOICES] }
    }

    pub fn reset(&mut self) {
        self.theta = [0.0; N_VOICES];
    }

    /// Compute dθ/dt for all voices given current phases `th`.
    ///
    /// dθᵢ/dt = ωᵢ + (K/N) Σⱼ sin(θⱼ − θᵢ)
    fn deriv(&self, th: &[f32; N_VOICES]) -> [f32; N_VOICES] {
        let coupling = self.k.clamp(0.05, 3.0) / N_VOICES as f32;
        let mut d = [0.0f32; N_VOICES];
        for i in 0..N_VOICES {
            d[i] = self.omega[i];
            for j in 0..N_VOICES {
                d[i] += coupling * (th[j] - th[i]).sin();
            }
        }
        d
    }

    /// Single RK4 step of duration `dt` (seconds).
    pub fn step(&mut self, dt: f32) {
        let k1 = self.deriv(&self.theta);
        let th2 = add_scaled(&self.theta, &k1, dt / 2.0);
        let k2 = self.deriv(&th2);
        let th3 = add_scaled(&self.theta, &k2, dt / 2.0);
        let k3 = self.deriv(&th3);
        let th4 = add_scaled(&self.theta, &k3, dt);
        let k4 = self.deriv(&th4);

        for i in 0..N_VOICES {
            let dth = dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            self.theta[i] = (self.theta[i] + dth).rem_euclid(TAU);
        }
    }

    /// Amplitude "hit intensity" for voice `v` at the current phase.
    /// Returns a value in [0, 1]: peaks at θ=0, decays as a Gaussian.
    pub fn hit_amplitude(&self, v: Voice) -> f32 {
        let th = self.theta[v as usize];
        let x = 1.0 - th.cos(); // 0 at θ=0, 2 at θ=π
        (-(x / (2.0 * HIT_SIGMA * HIT_SIGMA))).exp()
    }

    /// Global order parameter r = |1/N Σ e^{iθⱼ}|.
    /// r=1 → perfect synchrony, r=0 → incoherent. Useful as a "groove
    /// tightness" scalar the composer can query.
    pub fn order_parameter(&self) -> f32 {
        let re: f32 = self.theta.iter().map(|&th| th.cos()).sum::<f32>() / N_VOICES as f32;
        let im: f32 = self.theta.iter().map(|&th| th.sin()).sum::<f32>() / N_VOICES as f32;
        (re * re + im * im).sqrt()
    }

    /// Integrate `n_steps` steps of duration `dt` each.
    /// Returns `(theta_history, amplitude_history)` — each is [n_steps × N_VOICES].
    pub fn run(&mut self, n_steps: usize, dt: f32) -> (Vec<[f32; N_VOICES]>, Vec<[f32; N_VOICES]>) {
        let mut thetas = Vec::with_capacity(n_steps);
        let mut amps = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            self.step(dt);
            thetas.push(self.theta);
            amps.push([
                self.hit_amplitude(Voice::Kick),
                self.hit_amplitude(Voice::Hihat),
                self.hit_amplitude(Voice::Pad),
                self.hit_amplitude(Voice::Bass),
            ]);
        }
        (thetas, amps)
    }

    /// Run at 16th-note resolution for `n_bars` bars at `bpm`.
    /// Returns amplitude history [n_bars * 16 × N_VOICES].
    pub fn run_bars(&mut self, n_bars: usize, bpm: f32) -> Vec<[f32; N_VOICES]> {
        let sixteenth_sec = 60.0 / (bpm * 4.0);
        let n_steps = n_bars * 16;
        let (_, amps) = self.run(n_steps, sixteenth_sec);
        amps
    }
}

fn add_scaled(a: &[f32; N_VOICES], b: &[f32; N_VOICES], s: f32) -> [f32; N_VOICES] {
    let mut out = [0.0f32; N_VOICES];
    for i in 0..N_VOICES {
        out[i] = a[i] + b[i] * s;
    }
    out
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    #[test]
    fn order_parameter_starts_at_one() {
        // All phases at 0 → perfectly synchronised → r=1
        let k = KuramotoOscillators::default();
        let r = k.order_parameter();
        assert!((r - 1.0).abs() < 1e-5, "r={r}");
    }

    #[test]
    fn high_coupling_converges() {
        // With very strong coupling (K=5), all voices should lock quickly.
        let mut k = KuramotoOscillators::new([1.0, 1.0, 1.0, 1.0], 5.0);
        // Offset phases to test convergence
        k.theta = [0.0, PI / 4.0, PI / 2.0, 3.0 * PI / 4.0];
        for _ in 0..200 {
            k.step(0.05);
        }
        let r = k.order_parameter();
        assert!(r > 0.95, "expected high synchrony, got r={r:.3}");
    }

    #[test]
    fn low_coupling_does_not_fully_lock() {
        // K=0.1 << K_crit ≈ 0.77 for 4 oscillators → incoherent.
        let mut k = KuramotoOscillators::new([1.0, 2.0, 3.0, 4.0], 0.1);
        k.theta = [0.0, PI / 3.0, 2.0 * PI / 3.0, PI];
        for _ in 0..500 {
            k.step(0.02);
        }
        let r = k.order_parameter();
        assert!(r < 0.8, "expected loose coupling, got r={r:.3}");
    }

    #[test]
    fn hit_amplitude_peaks_at_zero_phase() {
        let mut k = KuramotoOscillators::default();
        k.theta[Voice::Kick as usize] = 0.0;
        let amp_zero = k.hit_amplitude(Voice::Kick);
        k.theta[Voice::Kick as usize] = PI;
        let amp_pi = k.hit_amplitude(Voice::Kick);
        assert!(amp_zero > 0.9, "expected peak at θ=0, got {amp_zero}");
        assert!(amp_pi < 0.05, "expected near-zero at θ=π, got {amp_pi}");
    }

    #[test]
    fn run_bars_length() {
        let mut k = KuramotoOscillators::default();
        let amps = k.run_bars(4, 128.0);
        assert_eq!(amps.len(), 4 * 16);
    }

    #[test]
    fn phases_stay_in_0_2pi() {
        let mut k = KuramotoOscillators::new([7.3, 3.1, 0.7, 2.2], 0.9);
        for _ in 0..1000 {
            k.step(0.05);
            for &th in &k.theta {
                assert!(th >= 0.0 && th < 2.0 * PI, "phase out of range: {th}");
            }
        }
    }
}
