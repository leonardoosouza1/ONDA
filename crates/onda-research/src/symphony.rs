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
pub fn build_default_layers(cfg: &SymphonyConfig) -> Vec<Box<dyn Layer>> {
    let kit = DrumKit::build(cfg.sr);
    let fx_set = FxSet::build(cfg.sr, 128.0);
    let amb_set = AmbientSet::build(8.0, 110.0, cfg.sr); // 8s drone, looped
    let melody_set = MelodySet::new(Scale::minor_pentatonic(220.0));

    vec![
        Box::new(AmbientLayer::new(amb_set)),
        Box::new(PadLayer::new(cfg.progression.clone(), cfg.sr)),
        Box::new(BassLayer::new(cfg.progression.clone())),
        Box::new(DrumLayer::new(kit)),
        Box::new(MelodyLayer::new(melody_set)),
        Box::new(FxLayer::new(fx_set)),
    ]
}

/// Run the full render loop. Returns peak-normalized mono audio.
pub fn render_symphony(score: Score, cfg: SymphonyConfig) -> Vec<f32> {
    let mut maestro = Maestro::new(score.clone());
    let mut bus = Bus::new();
    let mut layers = build_default_layers(&cfg);

    let total_steps = score.total_bars() * 16;
    let samples_per_step = (60.0 / (score.bpm * 4.0) * cfg.sr as f32).round() as usize;
    let tail = cfg.sr as usize; // 1 second
    let mut out = vec![0.0f32; total_steps * samples_per_step + tail];

    for step in 0..total_steps {
        maestro.update(&mut bus, step);
        let offset = step * samples_per_step;
        let mut frame_events = Vec::new();
        for layer in layers.iter_mut() {
            if !maestro.is_active(&bus, layer.id()) { continue; }
            // Special-case: Ambient and Fx are always-on regardless of section's active set
            // (already handled by their own logic; this guard just skips unwanted layers).
            let lo = layer.tick(&bus, samples_per_step, cfg.sr);
            let take = samples_per_step.min(out.len().saturating_sub(offset));
            for i in 0..take { out[offset + i] += lo.audio[i]; }
            frame_events.extend(lo.events);
        }
        for ev in frame_events { bus.publish(ev); }
        bus.advance_tick();
    }

    // Peak normalize
    let peak = out.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if peak > 1e-6 {
        let g = 0.95 / peak;
        for s in out.iter_mut() { *s *= g; }
    }
    out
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
        // Use a tiny custom score (4 bars total) to keep test fast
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
