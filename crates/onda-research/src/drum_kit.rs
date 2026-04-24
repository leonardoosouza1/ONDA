//! Drum kit synthesis — noise + filtered envelopes (TR-808/909 approach).
//!
//! Why noise-based instead of additive (Bessel modes)?
//!   Real drum sounds are NOT clean sinusoids. The "snap" of a snare and the
//!   "tsss" of a hihat come from BROADBAND NOISE shaped by filters and
//!   envelopes. Pure sinusoidal synthesis (even with Bessel modes) sounds
//!   tonal and bell-like, not percussive.
//!
//! All samples are pre-rendered at startup (one-time cost) and then mixed
//! into the output as needed. This decouples synthesis quality from real-time
//! constraints — we can spend 50ms once to make a great kick, then play it
//! thousands of times for free.
//!
//! Per-instrument design:
//!   Kick:   pitched sine sweep (130→50Hz) + lowpassed noise click + body
//!   Snare:  bandpass noise (1k-7kHz) + 220Hz body tone with quick decay
//!   Hihat:  highpass noise (>7kHz) with sharp envelope (60ms closed, 250ms open)
//!   Clap:   4 short noise bursts spaced 8ms apart (the "echo" sound)

use std::f32::consts::TAU;

/// SplitMix64 PRNG for deterministic white noise.
pub struct WhiteNoise { state: u64 }
impl WhiteNoise {
    pub fn new(seed: u64) -> Self { Self { state: seed.max(1) } }
    pub fn next(&mut self) -> f32 {
        let mut z = self.state.wrapping_add(0x9E3779B97F4A7C15);
        self.state = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / (1u32 << 23) as f32 - 1.0
    }
}

/// One-pole lowpass filter. alpha = 1 - exp(-TAU·fc/sr).
pub fn lowpass(input: &[f32], cutoff_hz: f32, sr: u32) -> Vec<f32> {
    let alpha = 1.0 - (-TAU * cutoff_hz / sr as f32).exp();
    let mut y = 0.0f32;
    input.iter().map(|&x| {
        y += alpha * (x - y);
        y
    }).collect()
}

/// One-pole highpass: y[n] = α·(y[n-1] + x[n] - x[n-1]).
pub fn highpass(input: &[f32], cutoff_hz: f32, sr: u32) -> Vec<f32> {
    let alpha = (-TAU * cutoff_hz / sr as f32).exp();
    let mut y = 0.0f32;
    let mut prev_x = 0.0f32;
    input.iter().map(|&x| {
        y = alpha * (y + x - prev_x);
        prev_x = x;
        y
    }).collect()
}

/// Render a kick drum sample (~400ms).
///
/// Architecture:
///   1. Pitched sine 130Hz → 50Hz exponential sweep over 50ms (the "thump")
///   2. Lowpass-filtered noise click (4kHz, 5ms decay) for beater attack
///   3. Body resonance via 180ms decay envelope on the sine
pub fn render_kick(sr: u32) -> Vec<f32> {
    let dur = (0.40 * sr as f32) as usize;
    let dt = 1.0 / sr as f32;
    let mut out = vec![0.0f32; dur];

    // 1. Pitched body: exponential sweep 130Hz → 50Hz, 50ms tau, 180ms decay
    let f_start = 130.0f32;
    let f_end = 50.0f32;
    let sweep_tau = 0.050f32;
    let body_decay = 0.180f32;
    let mut phase = 0.0f32;
    for (i, s) in out.iter_mut().enumerate() {
        let t = i as f32 * dt;
        let freq = f_end + (f_start - f_end) * (-t / sweep_tau).exp();
        phase += TAU * freq * dt;
        let env = (-t / body_decay).exp();
        *s += 0.95 * env * phase.sin();
    }

    // 2. Click transient: 8ms of lowpass-filtered noise
    let mut rng = WhiteNoise::new(42);
    let click_len = (0.012 * sr as f32) as usize;
    let click_noise: Vec<f32> = (0..click_len).map(|_| rng.next()).collect();
    let click_filtered = lowpass(&click_noise, 4000.0, sr);
    for (i, &n) in click_filtered.iter().enumerate() {
        if i >= dur { break; }
        let t = i as f32 * dt;
        let env = (-t / 0.005).exp();
        out[i] += 0.55 * env * n;
    }

    normalize_peak(&mut out, 0.95);
    out
}

/// Render a snare drum (~180ms).
///
/// Architecture:
///   1. Bandpass noise 1k–7kHz (the "rattle") with 80ms decay
///   2. 220Hz tonal body with 40ms decay (the "thud")
pub fn render_snare(sr: u32) -> Vec<f32> {
    let dur = (0.18 * sr as f32) as usize;
    let dt = 1.0 / sr as f32;
    let mut out = vec![0.0f32; dur];

    let mut rng = WhiteNoise::new(123);
    let noise: Vec<f32> = (0..dur).map(|_| rng.next()).collect();
    let bp = lowpass(&highpass(&noise, 1000.0, sr), 7000.0, sr);

    for (i, s) in out.iter_mut().enumerate() {
        let t = i as f32 * dt;
        let env_noise = (-t / 0.080).exp();
        let env_body = (-t / 0.040).exp();
        let body = (TAU * 220.0 * t).sin();
        *s = 0.70 * env_noise * bp[i] + 0.40 * env_body * body;
    }

    normalize_peak(&mut out, 0.95);
    out
}

/// Render a hihat (closed: ~60ms, open: ~250ms).
///
/// Architecture: highpass noise above 7kHz with exponential decay.
pub fn render_hihat(sr: u32, decay: f32) -> Vec<f32> {
    let dur = ((decay * 4.0).max(0.080) * sr as f32) as usize;
    let dt = 1.0 / sr as f32;
    let mut rng = WhiteNoise::new(7777);
    let noise: Vec<f32> = (0..dur).map(|_| rng.next()).collect();
    let hp = highpass(&noise, 7000.0, sr);

    let mut out = vec![0.0f32; dur];
    for (i, s) in out.iter_mut().enumerate() {
        let t = i as f32 * dt;
        let env = (-t / decay).exp();
        *s = env * hp[i];
    }
    normalize_peak(&mut out, 0.85);
    out
}

/// Render a clap (~300ms).
///
/// Architecture: 4 short bandpass-noise bursts spaced 8ms apart (creates
/// the characteristic "echo" of multiple hands clapping together) + a
/// longer noise tail simulating room reverb.
pub fn render_clap(sr: u32) -> Vec<f32> {
    let dur = (0.30 * sr as f32) as usize;
    let dt = 1.0 / sr as f32;
    let mut out = vec![0.0f32; dur];

    let mut rng = WhiteNoise::new(9999);
    let noise: Vec<f32> = (0..dur).map(|_| rng.next()).collect();
    let bp = lowpass(&highpass(&noise, 800.0, sr), 5000.0, sr);

    // Four bursts that crescendo to the "main" clap, then a soft tail.
    let bursts = [(0.000f32, 0.55f32), (0.008, 0.75), (0.016, 1.00), (0.024, 0.65)];
    let burst_decay = 0.012f32;
    for &(offset, amp) in &bursts {
        let start = (offset * sr as f32) as usize;
        for i in start..dur {
            let t = (i - start) as f32 * dt;
            let env = (-t / burst_decay).exp();
            out[i] += amp * env * bp[i];
        }
    }
    // Tail (suggests a room)
    let tail_start = (0.030 * sr as f32) as usize;
    let tail_decay = 0.080f32;
    for i in tail_start..dur {
        let t = (i - tail_start) as f32 * dt;
        let env = 0.35 * (-t / tail_decay).exp();
        out[i] += env * bp[i];
    }

    normalize_peak(&mut out, 0.90);
    out
}

fn normalize_peak(buf: &mut [f32], target: f32) {
    let peak = buf.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if peak > 1e-6 {
        let g = target / peak;
        for s in buf.iter_mut() { *s *= g; }
    }
}

/// A pre-rendered drum kit. Built once at startup, then mixed into output
/// at scheduled positions during composition.
#[derive(Debug, Clone)]
pub struct DrumKit {
    pub kick:  Vec<f32>,
    pub snare: Vec<f32>,
    pub hihat: Vec<f32>,
    pub clap:  Vec<f32>,
    pub sr: u32,
}

impl DrumKit {
    /// Build a fresh kit. Takes ~50ms total (negligible for a one-time cost).
    pub fn build(sr: u32) -> Self {
        Self {
            kick:  render_kick(sr),
            snare: render_snare(sr),
            hihat: render_hihat(sr, 0.060),
            clap:  render_clap(sr),
            sr,
        }
    }

    /// Mix `sample` into `output` starting at `offset`, scaled by `amp`.
    pub fn mix_at(output: &mut [f32], offset: usize, sample: &[f32], amp: f32) {
        let end = (offset + sample.len()).min(output.len());
        for i in 0..(end - offset) {
            output[offset + i] += sample[i] * amp;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kick_has_low_frequency_energy() {
        let sr = 44_100u32;
        let kick = render_kick(sr);
        assert!(!kick.is_empty());
        assert!(kick.iter().any(|&s| s.abs() > 0.5), "kick should have audible energy");
        // Peak should be near beginning (attack)
        let peak_idx = kick.iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .map(|(i, _)| i).unwrap();
        assert!(peak_idx < (0.020 * sr as f32) as usize, "peak should be in first 20ms (attack)");
    }

    #[test]
    fn hihat_is_high_frequency() {
        // Compare energy in lower vs upper half of spectrum (rough zero-crossing test)
        let sr = 44_100u32;
        let hh = render_hihat(sr, 0.060);
        let zero_crossings = hh.windows(2).filter(|w| w[0] * w[1] < 0.0).count();
        // 60ms of high-frequency content should have many zero crossings (≥ 1000)
        assert!(zero_crossings > 1000, "hihat should have many zero crossings, got {}", zero_crossings);
    }

    #[test]
    fn snare_is_finite_and_normalized() {
        let snare = render_snare(44_100);
        assert!(snare.iter().all(|s| s.is_finite()));
        let peak = snare.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak <= 1.0 + 1e-5);
    }

    #[test]
    fn clap_has_multiple_attack_peaks() {
        let sr = 44_100u32;
        let clap = render_clap(sr);
        // Find local energy peaks in first 40ms — should see 3-4 distinct bursts
        let win = (0.002 * sr as f32) as usize; // 2ms windows
        let mut energy_per_win = Vec::new();
        let limit = (0.040 * sr as f32) as usize;
        let mut i = 0;
        while i + win < limit {
            let e: f32 = clap[i..i+win].iter().map(|s| s*s).sum();
            energy_per_win.push(e);
            i += win;
        }
        // Count local maxima (peak > both neighbors)
        let local_max = energy_per_win.windows(3)
            .filter(|w| w[1] > w[0] && w[1] > w[2])
            .count();
        assert!(local_max >= 2, "clap should have multiple bursts, got {} maxima", local_max);
    }

    #[test]
    fn drum_kit_builds() {
        let kit = DrumKit::build(44_100);
        assert!(!kit.kick.is_empty());
        assert!(!kit.snare.is_empty());
        assert!(!kit.hihat.is_empty());
        assert!(!kit.clap.is_empty());
    }
}
