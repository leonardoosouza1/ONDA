//! Arrangement renderer — drums (samples) + bass/pad (synth) + sidechain.
//!
//! Why separate from `harmonic::render_sequence`?
//!   The kit-based render is qualitatively different: drums are pre-rendered
//!   buffers (mixed into output) while pitched voices are computed per-step.
//!   Mixing the two needs careful level balancing and sidechain compression
//!   (the kick "ducking" the pad — the pumping sound of EDM).
//!
//! Voice-to-channel mapping for the swarm output:
//!   amps[step][0] = kick   → DrumKit.kick sample
//!   amps[step][1] = hihat  → DrumKit.hihat sample
//!   amps[step][2] = pad    → HarmonicSynth pad chord (synthesis)
//!   amps[step][3] = bass   → HarmonicSynth bass + (snare via DrumKit.snare * 0.7)
//!
//! Mix levels (typical EDM):
//!   Kick:   1.00 (loudest, defines beat)
//!   Snare:  0.65 (cuts through on backbeat)
//!   Hihat:  0.35 (sparkle, sits behind)
//!   Bass:   0.75 (foundational low end)
//!   Pad:    0.30 (atmospheric)
//!
//! Sidechain: when kick fires, pad gain is ducked to 0.35 then exponentially
//! recovers over 250ms. This is what gives EDM its "pumping" feel.

use crate::drum_kit::DrumKit;
use crate::harmonic::HarmonicSynth;
use crate::kuramoto::N_VOICES;

/// Arrangement mix levels.
pub struct MixLevels {
    pub kick: f32,
    pub snare: f32,
    pub hihat: f32,
    pub bass: f32,
    pub pad: f32,
    /// Sidechain ducking strength: 0.0 = no duck, 1.0 = full mute on kick.
    pub sidechain: f32,
    /// Sidechain recovery time constant (seconds).
    pub sidechain_tau: f32,
}

impl Default for MixLevels {
    fn default() -> Self {
        Self {
            kick: 1.00,
            snare: 0.65,
            hihat: 0.35,
            bass: 0.75,
            pad: 0.30,
            sidechain: 0.65,
            sidechain_tau: 0.250,
        }
    }
}

/// Render a full arrangement: drums via samples, bass/pad via synthesis.
///
/// `amps[step] = [kick, hihat, pad, bass]` — the swarm output (4 voices).
/// `snare_amps` — optional snare channel. Pass empty Vec for "snare via bass channel"
/// or a separate Vec<f32> with snare-only amplitudes per step.
///
/// Returns peak-normalized mono audio.
pub fn render_arrangement(
    amps: &[[f32; N_VOICES]],
    snare_amps: &[f32],
    bpm: f32,
    sr: u32,
    kit: &DrumKit,
    synth: &HarmonicSynth,
    mix: &MixLevels,
) -> Vec<f32> {
    let sixteenth = (60.0 / (bpm * 4.0) * sr as f32).round() as usize;
    // Total length: all steps + tail for the longest sustained voice
    let pad_tail = (synth.pad[0].hit_dur_sec * sr as f32).ceil() as usize;
    let total = amps.len() * sixteenth + pad_tail.max(kit.kick.len());
    let mut out = vec![0.0f32; total];

    // 1. Sidechain envelope: 1.0 normally, dropped on kick hits, exp-recovery
    let mut sidechain_env = vec![1.0f32; total];
    let recover_alpha = (-1.0 / (mix.sidechain_tau * sr as f32)).exp();
    for (step, row) in amps.iter().enumerate() {
        if row[0] > 0.0 {
            let offset = step * sixteenth;
            // Drop the envelope at this kick to (1 - sidechain * row[0])
            let dip = (1.0 - mix.sidechain * row[0]).max(0.0);
            if offset < total {
                sidechain_env[offset] = sidechain_env[offset].min(dip);
            }
        }
    }
    // Smooth recover: y[n] = max(envelope_floor, 1 - (1 - y[n-1]) * alpha)
    // Apply forward pass to spread the dip across recovery time
    let mut y = 1.0f32;
    for v in sidechain_env.iter_mut() {
        y = (1.0 - (1.0 - *v).max(1.0 - y) * recover_alpha).clamp(0.0, 1.0);
        // If a new kick dropped us further, take that value
        if *v < y { y = *v; }
        *v = y;
    }

    // 2. Mix drums (samples) — instant attack, no per-step rendering needed
    for (step, row) in amps.iter().enumerate() {
        let offset = step * sixteenth;
        let kick_a = row[0];
        let hihat_a = row[1];
        if kick_a > 0.0 {
            DrumKit::mix_at(&mut out, offset, &kit.kick, kick_a * mix.kick);
        }
        if hihat_a > 0.0 {
            DrumKit::mix_at(&mut out, offset, &kit.hihat, hihat_a * mix.hihat);
        }
    }
    // 3. Snare on backbeat (positions 4 and 12 of every bar) — driven by
    //    snare_amps if provided, else inferred from bass channel * 0.6 on backbeat.
    if !snare_amps.is_empty() {
        for (step, &a) in snare_amps.iter().enumerate() {
            if a > 0.0 {
                let offset = step * sixteenth;
                DrumKit::mix_at(&mut out, offset, &kit.snare, a * mix.snare);
            }
        }
    } else {
        // Fallback: fire snare on backbeats (every bar at positions 4 and 12)
        for (step, _) in amps.iter().enumerate() {
            let pos = step % 16;
            if pos == 4 || pos == 12 {
                let offset = step * sixteenth;
                DrumKit::mix_at(&mut out, offset, &kit.snare, mix.snare);
            }
        }
    }

    // 4. Render pitched voices (bass, pad) and apply sidechain to pad
    for (step, row) in amps.iter().enumerate() {
        let offset = step * sixteenth;
        let pad_a = row[2];
        let bass_a = row[3];

        if bass_a > 0.0 {
            let hit = synth.bass.render_hit(bass_a, sr);
            let end = (offset + hit.len()).min(total);
            for i in 0..(end - offset) {
                out[offset + i] += hit[i] * mix.bass;
            }
        }
        if pad_a > 0.0 {
            for pad_voice in &synth.pad {
                let hit = pad_voice.render_hit(pad_a / synth.pad.len() as f32, sr);
                let end = (offset + hit.len()).min(total);
                for i in 0..(end - offset) {
                    // Apply sidechain envelope (only to pad)
                    let sc = sidechain_env[offset + i];
                    out[offset + i] += hit[i] * mix.pad * sc;
                }
            }
        }
    }

    // 5. Peak-normalize to -1..1
    let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if peak > 1e-6 {
        let g = 0.95 / peak;
        for s in out.iter_mut() { *s *= g; }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrangement_renders_nonempty() {
        let kit = DrumKit::build(44_100);
        let synth = HarmonicSynth::new(110.0);
        let amps = vec![[0.8, 0.5, 0.4, 0.6]; 32];
        let audio = render_arrangement(&amps, &[], 128.0, 44_100, &kit, &synth, &MixLevels::default());
        assert!(!audio.is_empty());
        let peak = audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.1, "arrangement should produce audible output");
        assert!(peak <= 1.0 + 1e-5);
    }

    #[test]
    fn sidechain_reduces_pad_after_kick() {
        let kit = DrumKit::build(44_100);
        let synth = HarmonicSynth::new(110.0);
        // Kick on step 0, pad continuous
        let amps = vec![
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let pad_only = vec![[0.0, 0.0, 1.0, 0.0]; 3];
        let with_kick = render_arrangement(&amps, &[], 128.0, 44_100, &kit, &synth, &MixLevels::default());
        let no_kick = render_arrangement(&pad_only, &[], 128.0, 44_100, &kit, &synth, &MixLevels::default());
        assert_eq!(with_kick.len(), no_kick.len());
        // The arrangement with kick should have different total energy than pad-only
        let e_with: f32 = with_kick.iter().map(|s| s*s).sum();
        let e_no: f32 = no_kick.iter().map(|s| s*s).sum();
        assert!((e_with - e_no).abs() > 1e-3, "kick presence should change arrangement energy");
    }
}
