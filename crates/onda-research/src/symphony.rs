//! Symphony: assembles Maestro + Bus + Layers and drives the render loop.

use crate::bus::{Bus, LayerId};
use crate::layer::Layer;
use crate::layers::{AmbientLayer, BassLayer, DrumLayer, FxLayer, MelodyLayer, PadLayer};
use crate::maestro::Maestro;
use crate::score::Score;
use crate::sets::ambient::AmbientSet;
use crate::sets::drumkit::DrumKit;
use crate::sets::fx::FxSet;
use crate::sets::harmony::Progression;
use crate::sets::melody::{MelodySet, Scale};

pub struct SymphonyConfig {
    pub sr: u32,
    pub progression: Progression,
}

impl Default for SymphonyConfig {
    fn default() -> Self {
        Self { sr: 44_100, progression: Progression::a_minor_pop() }
    }
}

/// Build the standard 6-layer ensemble for the given config.
/// Kept for backward compatibility / external callers.
pub fn build_default_layers(cfg: &SymphonyConfig) -> Vec<Box<dyn Layer>> {
    let kit = DrumKit::build(cfg.sr);
    let fx_set = FxSet::build(cfg.sr, 128.0);
    let amb_set = AmbientSet::build(8.0, 110.0, cfg.sr);
    let melody_set = MelodySet::new(Scale::minor_pentatonic(220.0));

    vec![
        Box::new(AmbientLayer::new(amb_set)),
        Box::new(PadLayer::new(cfg.progression.clone(), cfg.sr)),
        Box::new(BassLayer::new(cfg.progression.clone())),
        Box::new(DrumLayer::new(kit)),
        Box::new(MelodyLayer::new(melody_set, cfg.progression.clone())),
        Box::new(FxLayer::new(fx_set)),
    ]
}

/// Pick a progression for a given section index (rotates through styles).
fn progression_for_section(idx: usize) -> Progression {
    match idx {
        0 | 1 | 2 => Progression::a_minor_pop(),
        3 => Progression::techno_dorian(),
        4 | 5 => Progression::deep_house_minor(),
        _ => Progression::a_minor_pop(),
    }
}

/// Run the full render loop. Returns peak-normalized mono audio.
pub fn render_symphony(score: Score, cfg: SymphonyConfig) -> Vec<f32> {
    let mut maestro = Maestro::new(score.clone());
    let mut bus = Bus::new();

    // Typed handles — direct calls per layer, allows mid-render mutation.
    let kit = DrumKit::build(cfg.sr);
    let fx_set = FxSet::build(cfg.sr, score.bpm);
    let amb_set = AmbientSet::build(8.0, 110.0, cfg.sr);
    let melody_set = MelodySet::new(Scale::minor_pentatonic(220.0));

    let mut ambient = AmbientLayer::new(amb_set);
    let mut pad = PadLayer::new(cfg.progression.clone(), cfg.sr);
    let mut bass = BassLayer::new(cfg.progression.clone());
    let mut drum = DrumLayer::new(kit);
    let mut melody = MelodyLayer::new(melody_set, cfg.progression.clone());
    let mut fx = FxLayer::new(fx_set);

    let total_steps = score.total_bars() * 16;
    let samples_per_step = (60.0 / (score.bpm * 4.0) * cfg.sr as f32).round() as usize;
    let tail = cfg.sr as usize; // 1 second
    let mut out = vec![0.0f32; total_steps * samples_per_step + tail];

    let mut last_section_idx: Option<usize> = None;

    for step in 0..total_steps {
        maestro.update(&mut bus, step);

        // Detect section change → rotate progressions on bass / pad / melody
        let bar = bus.state.bar;
        if bar < score.total_bars() {
            let (sec_idx, _) = score.section_at_bar(bar);
            if last_section_idx != Some(sec_idx) {
                let prog = progression_for_section(sec_idx);
                bass.set_progression(prog.clone());
                pad.set_progression(prog.clone());
                melody.set_progression(prog);
                last_section_idx = Some(sec_idx);
            }
        }

        let offset = step * samples_per_step;
        let mut frame_events = Vec::new();

        // Helper to call a layer if active and mix its output.
        macro_rules! tick_layer {
            ($layer:expr) => {
                if maestro.is_active(&bus, $layer.id()) {
                    let lo = $layer.tick(&bus, samples_per_step, cfg.sr);
                    let take = samples_per_step.min(out.len().saturating_sub(offset));
                    for i in 0..take { out[offset + i] += lo.audio[i]; }
                    frame_events.extend(lo.events);
                }
            };
        }

        tick_layer!(ambient);
        tick_layer!(pad);
        tick_layer!(bass);
        tick_layer!(drum);
        tick_layer!(melody);
        tick_layer!(fx);

        for ev in frame_events { bus.publish(ev); }
        bus.advance_tick();
    }

    // Light Schroeder reverb for space (especially helps snare and melody)
    apply_reverb(&mut out, cfg.sr);

    // Peak normalize
    let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if peak > 1e-6 {
        let g = 0.95 / peak;
        for s in out.iter_mut() { *s *= g; }
    }
    out
}

/// Tiny Schroeder-style reverb: two parallel delays + feedback, dry/wet 85/15.
/// Cheap, in-place, no allocations beyond two scratch buffers.
fn apply_reverb(out: &mut Vec<f32>, sr: u32) {
    let delay1 = (0.029 * sr as f32) as usize;  // 29ms
    let delay2 = (0.043 * sr as f32) as usize;  // 43ms
    let feedback = 0.35f32;
    let wet = 0.15f32;
    let n = out.len();
    let dry: Vec<f32> = out.clone();
    let mut buf1 = vec![0.0f32; n + delay1];
    let mut buf2 = vec![0.0f32; n + delay2];
    for i in 0..n {
        let in1 = dry[i] + feedback * buf1.get(i).copied().unwrap_or(0.0);
        let in2 = dry[i] + feedback * buf2.get(i).copied().unwrap_or(0.0);
        buf1[i + delay1] = in1;
        buf2[i + delay2] = in2;
        let wet_sample = 0.5 * (buf1[i] + buf2[i]);
        out[i] = (1.0 - wet) * dry[i] + wet * wet_sample;
    }
}

/// Headless variant from Phase 1 (kept for tests).
pub fn run_headless(score: Score) -> usize {
    let mut maestro = Maestro::new(score.clone());
    let mut bus = Bus::new();
    let total_steps = score.total_bars() * 16;
    for step in 0..total_steps {
        maestro.update(&mut bus, step);
        bus.advance_tick();
    }
    bus.state.bar
}

// suppress unused-import warning on LayerId in some build configs
#[allow(dead_code)]
fn _layer_id_marker() -> LayerId { LayerId::Drum }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_loop_walks_full_score() {
        let score = Score::default_edm();
        let last_bar = run_headless(score);
        assert_eq!(last_bar, 63);
    }

    #[test]
    fn render_symphony_short_score_produces_audio() {
        let mut score = Score::default_edm();
        score.sections.truncate(2);
        score.sections[0].bars = 2;
        score.sections[1].bars = 2;
        let cfg = SymphonyConfig { sr: 22_050, progression: Progression::a_minor_pop() };
        let audio = render_symphony(score, cfg);
        let peak = audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.1, "symphony should produce audible output, got peak {}", peak);
        assert!(peak <= 1.0 + 1e-5);
    }
}
