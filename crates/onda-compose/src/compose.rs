//! Top-level composer: orchestrates rhythm, harmony, melody, and synth into
//! a full stereo `AudioBuffer`.
//!
//! This version is arrangement-aware. Voices are gated per-section so the
//! track actually has shape: intro → build → drop → break → drop → outro.
//! Melody is motif-based (one phrase, repeated and varied across chord
//! changes) rather than a random Markov walk. Bass locks to the kick
//! downbeat so drums and sub groove as a unit.

use onda_core::{AudioBuffer, SAMPLE_RATE};

use crate::arrangement::{default_arrangement, section_for_bar, Section, VoiceMask};
use crate::harmony::{chord_progression, midi_to_hz, Key, Mode, Scale};
use crate::melody::generate_phrased_melody;
use crate::rhythm::{
    add_ghost_snares, backbeat, four_on_floor, from_density, hihat_16ths, hihat_8ths,
    humanize,
};
use crate::rng::Rng;
use crate::synth::{render_hihat, render_kick, render_lead, render_pad, render_sub};

const SR: f32 = SAMPLE_RATE as f32;
const STEPS_PER_BAR: usize = 16; // 16th-note resolution

/// Mood / energy knobs. Values in [0,1] unless noted.
#[derive(Debug, Clone, Copy)]
pub struct Vibe {
    pub density: f32,
    pub darkness: f32,
    pub bass_pressure: f32,
    pub brightness: f32,
}

impl Default for Vibe {
    fn default() -> Self {
        Self {
            density: 0.6,
            darkness: 0.7,
            bass_pressure: 1.0,
            brightness: 0.7,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompositionParams {
    pub bpm: f32,
    pub bars: u32,
    pub key: Key,
    pub mode: Mode,
    pub seed: u64,
    pub vibe: Vibe,
    /// Optional 16-step learned rhythm density. When present, drives the
    /// hi-hat pattern instead of the default 8th/16th grid. This is how
    /// `onda-train` injects k-means archetypes into rendering.
    pub rhythm_archetype: Option<Vec<f32>>,
}

impl Default for CompositionParams {
    fn default() -> Self {
        Self {
            bpm: 128.0,
            bars: 16,
            key: Key::A,
            mode: Mode::Minor,
            seed: 42,
            vibe: Vibe::default(),
            rhythm_archetype: None,
        }
    }
}

#[inline]
fn step_to_sample(step: f32, bpm: f32) -> usize {
    let secs_per_step = 60.0 / (bpm * 4.0);
    (step * secs_per_step * SR) as usize
}

/// Render a full composition.
pub fn compose(params: &CompositionParams) -> AudioBuffer {
    let mut rng = Rng::new(params.seed);
    let scale = Scale::new(params.key, params.mode);

    let total_steps = params.bars as usize * STEPS_PER_BAR;
    let steps_per_chord = STEPS_PER_BAR; // one chord per bar
    let total_samples = step_to_sample(total_steps as f32 + 8.0, params.bpm);

    // Per-voice mono buffers.
    let mut kick_buf = vec![0.0f32; total_samples];
    let mut snare_buf = vec![0.0f32; total_samples];
    let mut hat_buf = vec![0.0f32; total_samples];
    let mut bass_buf = vec![0.0f32; total_samples];
    let mut lead_buf = vec![0.0f32; total_samples];
    let mut pad_buf = vec![0.0f32; total_samples];

    // Arrangement: which voices in which bar.
    let sections = default_arrangement(params.bars);

    // Drum templates (one-bar patterns; applied per bar with section gating).
    let kick_pat = four_on_floor(STEPS_PER_BAR);
    let mut snare_pat = backbeat(STEPS_PER_BAR);
    // Hi-hat pattern: prefer learned archetype if the caller passed one,
    // otherwise fall back to the density-driven 8th/16th grid.
    let mut hat_pat = match &params.rhythm_archetype {
        Some(arc) if arc.len() == STEPS_PER_BAR => {
            // Lower threshold when the dataset is dense (denser archetypes
            // have more small peaks we want to keep).
            let thr = (0.28 - 0.10 * params.vibe.density).clamp(0.12, 0.35);
            from_density(arc, thr)
        }
        _ => {
            if params.vibe.density > 0.55 {
                hihat_16ths(STEPS_PER_BAR)
            } else {
                hihat_8ths(STEPS_PER_BAR)
            }
        }
    };
    humanize(&mut snare_pat, &mut rng, 0.08);
    humanize(&mut hat_pat, &mut rng, 0.12);
    if params.vibe.density > 0.6 {
        add_ghost_snares(&mut snare_pat, &mut rng, 0.18);
    }

    // Harmony.
    let progression = chord_progression(params.mode, params.bars);
    let chord_degrees = progression.degrees.clone();
    let secs_per_bar = 4.0 * 60.0 / params.bpm;

    // ──────────────────────────────────────────────────────────────────
    // Per-bar render — each voice checks its section mask.
    // ──────────────────────────────────────────────────────────────────
    for bar in 0..params.bars as usize {
        let section = section_for_bar(&sections, bar).cloned().unwrap_or(Section {
            name: "default",
            start_bar: bar,
            len_bars: 1,
            voices: VoiceMask::ALL,
            intensity: 0.8,
            fill_on_last_bar: false,
        });
        let voices = section.voices;
        let intensity = section.intensity;
        let is_fill_bar = section.is_last_bar(bar);
        let bar_step0 = bar * STEPS_PER_BAR;

        // ── Kick ──────────────────────────────────────────────────
        if voices.kick {
            for (i, &on) in kick_pat.steps.iter().enumerate() {
                // On fill bars, drop the kick in the last quarter to leave
                // space for a snare roll / transition.
                if is_fill_bar && i >= 12 {
                    continue;
                }
                if on {
                    let step_f = (bar_step0 + i) as f32 + kick_pat.micro[i];
                    let start = step_to_sample(step_f, params.bpm);
                    let vel = kick_pat.velocity[i] * (0.8 + 0.2 * intensity);
                    render_kick(&mut kick_buf, start, vel);
                }
            }
        }

        // ── Snare ──────────────────────────────────────────────────
        if voices.snare {
            for (i, &on) in snare_pat.steps.iter().enumerate() {
                if on {
                    let step_f = (bar_step0 + i) as f32 + snare_pat.micro[i];
                    let start = step_to_sample(step_f, params.bpm);
                    let vel = snare_pat.velocity[i] * 0.9 * (0.75 + 0.25 * intensity);
                    render_hihat(&mut snare_buf, start, vel, true);
                }
            }
            // Snare fill: 16th-note roll on last half of fill bars.
            if is_fill_bar {
                for i in 8..16 {
                    let roll_vel = 0.35 + (i as f32 - 8.0) * 0.08;
                    let step_f = (bar_step0 + i) as f32;
                    let start = step_to_sample(step_f, params.bpm);
                    render_hihat(&mut snare_buf, start, roll_vel * intensity, false);
                }
            }
        }

        // ── Hat ────────────────────────────────────────────────────
        if voices.hat {
            for (i, &on) in hat_pat.steps.iter().enumerate() {
                if on {
                    let step_f = (bar_step0 + i) as f32 + hat_pat.micro[i];
                    let start = step_to_sample(step_f, params.bpm);
                    let vel = hat_pat.velocity[i] * (0.7 + 0.3 * intensity);
                    render_hihat(&mut hat_buf, start, vel, false);
                }
            }
        }

        // ── Bass (locked to kick downbeats) ──────────────────────
        // Bass plays on every kick, one note per quarter (four-on-floor bass)
        // with the current chord root. This is what glues drums and sub
        // together as a single rhythmic element.
        if voices.bass {
            let root_midi = scale.degree_to_midi(chord_degrees[bar], -1);
            let freq = midi_to_hz(root_midi);
            for q in 0..4 {
                if is_fill_bar && q == 3 {
                    continue; // leave the last beat open for the fill
                }
                let step = (bar_step0 + q * 4) as f32;
                let start = step_to_sample(step, params.bpm);
                // Quarter-length sub with natural release shape via render_sub.
                let dur = secs_per_bar * 0.23;
                let vel = 0.9 * params.vibe.bass_pressure * (0.8 + 0.2 * intensity);
                render_sub(&mut bass_buf, start, freq, dur, vel);
            }
        }

        // ── Pad (held triad per bar) ─────────────────────────────
        if voices.pad {
            let start = step_to_sample(bar_step0 as f32, params.bpm);
            let dur = secs_per_bar * 1.02;
            let triad = scale.triad(chord_degrees[bar], 1);
            for &m in &triad {
                let f = midi_to_hz(m);
                render_pad(&mut pad_buf, start, f, dur, 0.7 * intensity);
            }
        }
    }

    // ──────────────────────────────────────────────────────────────────
    // Melody (motif-based): generated once across the whole progression.
    // We mask it per-section so it only sounds in sections that want lead.
    // ──────────────────────────────────────────────────────────────────
    let melody_octave = if params.vibe.darkness > 0.5 { 1 } else { 2 };
    let melody = generate_phrased_melody(
        scale,
        &chord_degrees,
        steps_per_chord,
        melody_octave,
        &mut rng,
    );
    for note in &melody {
        let bar = note.step / STEPS_PER_BAR;
        let section = match section_for_bar(&sections, bar) {
            Some(s) => s,
            None => continue,
        };
        if !section.voices.lead {
            continue;
        }
        let start = step_to_sample(note.step as f32, params.bpm);
        let dur = note.length as f32 * (60.0 / (params.bpm * 4.0));
        let freq = midi_to_hz(note.midi);
        let vel = note.velocity
            * section.intensity
            * (0.6 + 0.4 * params.vibe.brightness);
        render_lead(&mut lead_buf, start, freq, dur, vel);
    }

    // ──────────────────────────────────────────────────────────────────
    // Stereo mix + Haas widening on pad/lead.
    // ──────────────────────────────────────────────────────────────────
    let haas_samples = (0.015 * SR) as usize;
    let mut stereo = vec![0.0f32; total_samples * 2];

    let kick_g = 1.1;
    let snare_g = 0.55;
    let hat_g = 0.45;
    let bass_g = 1.0 * params.vibe.bass_pressure.clamp(0.5, 1.4);
    let lead_g = 0.65;
    let pad_g = 0.45 * (1.2 - 0.5 * params.vibe.darkness);

    for i in 0..total_samples {
        let kick = kick_buf[i] * kick_g;
        let snare = snare_buf[i] * snare_g;
        let hat = hat_buf[i] * hat_g;
        let bass = bass_buf[i] * bass_g;
        let lead_l = lead_buf[i] * lead_g;
        let lead_r = if i >= haas_samples {
            lead_buf[i - haas_samples] * lead_g
        } else {
            0.0
        };
        let pad_l = pad_buf[i] * pad_g;
        let pad_r = if i >= haas_samples / 2 {
            pad_buf[i - haas_samples / 2] * pad_g
        } else {
            0.0
        };

        let l = kick + snare + hat + bass + lead_l + pad_l;
        let r = kick + snare + hat + bass + lead_r + pad_r;
        stereo[i * 2] = l;
        stereo[i * 2 + 1] = r;
    }

    // Normalize + soft-clip.
    let peak = stereo
        .iter()
        .map(|x| x.abs())
        .fold(0.0f32, f32::max);
    let gain = if peak > 0.0 { (0.89 / peak).min(6.0) } else { 1.0 };
    for s in stereo.iter_mut() {
        *s = (*s * gain).tanh();
    }

    AudioBuffer {
        samples: stereo,
        sample_rate: SAMPLE_RATE,
        channels: 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_produces_nonzero_output() {
        let p = CompositionParams {
            bars: 4,
            ..Default::default()
        };
        let buf = compose(&p);
        assert_eq!(buf.channels, 2);
        let rms: f32 =
            (buf.samples.iter().map(|x| x * x).sum::<f32>() / buf.samples.len() as f32).sqrt();
        assert!(rms > 0.03, "expected audible RMS, got {rms}");
    }

    #[test]
    fn compose_is_deterministic_for_same_seed() {
        let p = CompositionParams {
            bars: 2,
            seed: 99,
            ..Default::default()
        };
        let a = compose(&p);
        let b = compose(&p);
        assert_eq!(a.samples.len(), b.samples.len());
        for i in 0..a.samples.len() {
            assert!((a.samples[i] - b.samples[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn compose_does_not_clip() {
        let p = CompositionParams {
            bars: 4,
            ..Default::default()
        };
        let buf = compose(&p);
        let peak = buf.samples.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        assert!(peak <= 1.0);
    }

    #[test]
    fn compose_has_quieter_intro_than_drop() {
        // Arrangement is working if the first bar's RMS is lower than
        // the middle (drop section).
        let p = CompositionParams {
            bars: 16,
            ..Default::default()
        };
        let buf = compose(&p);
        let samples_per_bar =
            (4.0 * 60.0 / p.bpm * SR as f32) as usize * 2;
        let rms = |s: &[f32]| (s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32).sqrt();
        let intro = rms(&buf.samples[..samples_per_bar]);
        let drop_start = samples_per_bar * 5; // bar 5 = inside drop_a
        let drop = rms(&buf.samples[drop_start..drop_start + samples_per_bar]);
        assert!(
            drop > intro * 1.3,
            "drop (RMS {drop:.3}) should be meaningfully louder than intro ({intro:.3})"
        );
    }
}
