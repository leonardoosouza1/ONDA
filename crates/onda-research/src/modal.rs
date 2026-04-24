//! Modal synthesis — physics-based drum/instrument voice generation.
//!
//! Each voice is a bank of decaying sinusoids:
//!   y(t) = Σᵢ Aᵢ · e^{−t/τᵢ} · sin(2π·fᵢ·t)
//!
//! Parameters (Aᵢ, fᵢ, τᵢ) are physically motivated per voice type
//! and can later be optimized against the modspec Bark-space loss.
//!
//! Pipeline:
//!   KuramotoOscillators → [[f32; N_VOICES]] hit amps
//!       → ModalSynth::render_sequence → mono f32 audio
//!       → (optional) bark_loss vs reference modspec

use std::f32::consts::TAU;

use crate::kuramoto::N_VOICES;
use crate::modspec::{extract_beat_sync, l2_normalize, N_BANDS};

// ─── Mode / ModalVoice ───────────────────────────────────────────────────────

/// A single resonant mode: amplitude, frequency (Hz), decay constant (s).
#[derive(Debug, Clone)]
pub struct Mode {
    pub amp: f32,
    pub freq: f32,
    pub decay_sec: f32,
}

/// One synthesized voice — a bank of `Mode`s sharing a hit trigger.
#[derive(Debug, Clone)]
pub struct ModalVoice {
    pub modes: Vec<Mode>,
    /// Maximum render duration per hit (seconds).
    pub hit_dur_sec: f32,
}

impl ModalVoice {
    /// Render one hit at `hit_amp` ∈ [0,1] into a buffer of samples.
    /// Length = ceil(hit_dur_sec × sr).
    pub fn render_hit(&self, hit_amp: f32, sr: u32) -> Vec<f32> {
        let n = (self.hit_dur_sec * sr as f32).ceil() as usize;
        let dt = 1.0 / sr as f32;
        let mut out = vec![0.0f32; n];
        for (i, s) in out.iter_mut().enumerate() {
            let t = i as f32 * dt;
            for m in &self.modes {
                *s += hit_amp * m.amp * (-t / m.decay_sec).exp() * (TAU * m.freq * t).sin();
            }
        }
        out
    }

    // ── Physically motivated presets ──────────────────────────────────────

    /// Kick: thud body (60 Hz) + punch (120 Hz) + click transient (3 kHz).
    pub fn kick() -> Self {
        Self {
            modes: vec![
                Mode { amp: 1.0, freq: 60.0,   decay_sec: 0.15 },
                Mode { amp: 0.4, freq: 120.0,  decay_sec: 0.05 },
                Mode { amp: 0.2, freq: 180.0,  decay_sec: 0.08 },
                Mode { amp: 0.6, freq: 3000.0, decay_sec: 0.006 },
            ],
            hit_dur_sec: 0.35,
        }
    }

    /// Hihat: metallic cluster 6–16 kHz with fast decay.
    pub fn hihat() -> Self {
        Self {
            modes: vec![
                Mode { amp: 0.8, freq: 6_000.0,  decay_sec: 0.015 },
                Mode { amp: 0.7, freq: 8_000.0,  decay_sec: 0.020 },
                Mode { amp: 0.6, freq: 10_000.0, decay_sec: 0.010 },
                Mode { amp: 0.5, freq: 12_000.0, decay_sec: 0.008 },
                Mode { amp: 0.4, freq: 14_000.0, decay_sec: 0.006 },
                Mode { amp: 0.3, freq: 16_000.0, decay_sec: 0.004 },
            ],
            hit_dur_sec: 0.08,
        }
    }

    /// Pad: A-minor triad (A3/C4/E4/A4) with long sustain.
    pub fn pad() -> Self {
        Self {
            modes: vec![
                Mode { amp: 1.0, freq: 220.0, decay_sec: 0.8 }, // A3
                Mode { amp: 0.7, freq: 261.0, decay_sec: 0.6 }, // C4
                Mode { amp: 0.5, freq: 330.0, decay_sec: 0.5 }, // E4
                Mode { amp: 0.3, freq: 440.0, decay_sec: 0.3 }, // A4
            ],
            hit_dur_sec: 1.2,
        }
    }

    /// Bass: A1 fundamental + octave + fifth, medium decay.
    pub fn bass() -> Self {
        Self {
            modes: vec![
                Mode { amp: 1.0, freq: 55.0,  decay_sec: 0.4 }, // A1
                Mode { amp: 0.5, freq: 110.0, decay_sec: 0.2 }, // A2
                Mode { amp: 0.2, freq: 165.0, decay_sec: 0.1 }, // E3
            ],
            hit_dur_sec: 0.5,
        }
    }
}

// ─── ModalSynth ──────────────────────────────────────────────────────────────

/// 4-voice modal synthesizer: kick / hihat / pad / bass.
pub struct ModalSynth {
    pub voices: [ModalVoice; N_VOICES],
    /// Steps with hit_amp below this are skipped (silence tiny tails).
    pub hit_threshold: f32,
}

impl ModalSynth {
    pub fn new() -> Self {
        Self {
            voices: [
                ModalVoice::kick(),
                ModalVoice::hihat(),
                ModalVoice::pad(),
                ModalVoice::bass(),
            ],
            hit_threshold: 0.25,
        }
    }

    /// Render Kuramoto amplitude steps to mono f32 audio.
    ///
    /// `amps[step][voice]` — Kuramoto hit amplitude, one entry per 16th-note.
    /// Returns peak-normalized mono samples at `sr` Hz.
    pub fn render_sequence(&self, amps: &[[f32; N_VOICES]], bpm: f32, sr: u32) -> Vec<f32> {
        let sixteenth = (60.0 / (bpm * 4.0) * sr as f32).round() as usize;
        let tail = self
            .voices
            .iter()
            .map(|v| (v.hit_dur_sec * sr as f32).ceil() as usize)
            .max()
            .unwrap_or(0);
        let total = amps.len() * sixteenth + tail;
        let mut out = vec![0.0f32; total];

        for (step, amp_row) in amps.iter().enumerate() {
            let offset = step * sixteenth;
            for (v, &hit_amp) in amp_row.iter().enumerate() {
                if hit_amp < self.hit_threshold {
                    continue;
                }
                let hit = self.voices[v].render_hit(hit_amp, sr);
                let end = (offset + hit.len()).min(total);
                for (i, &s) in hit[..(end - offset)].iter().enumerate() {
                    out[offset + i] += s;
                }
            }
        }

        // Peak-normalize to ±1
        let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        if peak > 1e-6 {
            for s in out.iter_mut() {
                *s /= peak;
            }
        }
        out
    }
}

impl Default for ModalSynth {
    fn default() -> Self {
        Self::new()
    }
}

// ─── Bark-space perceptual loss ───────────────────────────────────────────────

/// MSE between the modspec of `rendered` mono audio and `target` modspec steps.
///
/// Both sides are L2-normalized per step before comparison, matching the
/// training pipeline. Lower = rendered audio is closer to the reference
/// in perceptual (ERB) spectral content.
pub fn bark_loss(rendered: &[f32], sr: u32, bpm: f32, target: &[[f32; N_BANDS]]) -> f32 {
    let mut steps = extract_beat_sync(rendered, 1, sr, bpm);
    for s in steps.iter_mut() {
        l2_normalize(s);
    }
    let n = steps.len().min(target.len());
    if n == 0 {
        return 0.0;
    }
    let mut total = 0.0f32;
    for i in 0..n {
        for b in 0..N_BANDS {
            let diff = steps[i][b] - target[i][b];
            total += diff * diff;
        }
    }
    total / (n * N_BANDS) as f32
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_hit_correct_length() {
        let sr = 44_100u32;
        let voice = ModalVoice::kick();
        let hit = voice.render_hit(1.0, sr);
        let expected = (voice.hit_dur_sec * sr as f32).ceil() as usize;
        assert_eq!(hit.len(), expected);
    }

    #[test]
    fn render_hit_amplitude_linear() {
        let sr = 44_100u32;
        let voice = ModalVoice::kick();
        let h1 = voice.render_hit(1.0, sr);
        let h2 = voice.render_hit(0.5, sr);
        let peak = |v: &[f32]| v.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        let ratio = peak(&h1) / peak(&h2);
        assert!((ratio - 2.0).abs() < 0.01, "expected 2× ratio, got {ratio:.3}");
    }

    #[test]
    fn render_hit_silent_at_zero() {
        let sr = 44_100u32;
        let hit = ModalVoice::kick().render_hit(0.0, sr);
        let peak = hit.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak < 1e-9, "expected silence at hit_amp=0, peak={peak}");
    }

    #[test]
    fn render_sequence_minimum_length() {
        let sr = 44_100u32;
        let bpm = 128.0f32;
        let synth = ModalSynth::new();
        let amps = vec![[1.0f32; N_VOICES]; 64];
        let audio = synth.render_sequence(&amps, bpm, sr);
        let sixteenth = (60.0 / (bpm * 4.0) * sr as f32).round() as usize;
        assert!(audio.len() >= 64 * sixteenth, "audio too short: {}", audio.len());
    }

    #[test]
    fn render_sequence_peak_normalized() {
        let sr = 44_100u32;
        let synth = ModalSynth::new();
        let amps = vec![[1.0f32; N_VOICES]; 32];
        let audio = synth.render_sequence(&amps, 128.0, sr);
        let peak = audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak <= 1.0 + 1e-5, "peak {peak:.6} exceeds 1.0");
    }

    #[test]
    fn bark_loss_identical_is_zero() {
        let sr = 44_100u32;
        let bpm = 128.0f32;
        let synth = ModalSynth::new();
        let amps = vec![[1.0f32; N_VOICES]; 32];
        let audio = synth.render_sequence(&amps, bpm, sr);
        let mut steps = extract_beat_sync(&audio, 1, sr, bpm);
        for s in steps.iter_mut() {
            l2_normalize(s);
        }
        let loss = bark_loss(&audio, sr, bpm, &steps);
        assert!(loss < 1e-5, "identical modspec loss should be ~0, got {loss}");
    }
}
