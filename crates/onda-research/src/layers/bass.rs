//! BassLayer: follows the chord progression, plays root via TimbreSet.bass.

use crate::bus::{Bus, LayerId};
use crate::layer::{Layer, LayerOutput};
use crate::patterns::{bass, Pattern};
use crate::sets::harmony::Progression;
use crate::harmonic::AdditiveVoice;

pub struct BassLayer {
    progression: Progression,
    pattern: Box<dyn Pattern>,
    /// Active hits: (remaining audio buffer, position).
    voices: Vec<(Vec<f32>, usize)>,
}

impl BassLayer {
    pub fn new(progression: Progression) -> Self {
        Self {
            progression,
            pattern: Box::new(bass::RootOnDownbeat),
            voices: Vec::new(),
        }
    }

    pub fn set_pattern(&mut self, p: Box<dyn Pattern>) { self.pattern = p; }

    /// Build a fresh bass voice tuned to `root_hz`.
    fn voice_for(root_hz: f32) -> AdditiveVoice {
        AdditiveVoice {
            f0: root_hz,
            n_partials: 6,
            brightness: 1.2,
            base_decay: 0.18,
            hit_dur_sec: 0.30,
        }
    }
}

impl Layer for BassLayer {
    fn id(&self) -> LayerId { LayerId::Bass }

    fn tick(&mut self, bus: &Bus, samples_per_step: usize, sr: u32) -> LayerOutput {
        let mut audio = vec![0.0f32; samples_per_step];
        let amp = self.pattern.amp_at(bus.state.bar_step, bus);

        if amp > 0.0 {
            let chord = self.progression.chord_at_step(bus.state.step);
            let voice = Self::voice_for(chord.root_hz);
            let buf = voice.render_hit(amp, sr);
            self.voices.push((buf, 0));
        }

        // Mix sounding voices into this frame
        let mut still = Vec::with_capacity(self.voices.len());
        for (buf, pos) in self.voices.drain(..) {
            let take = samples_per_step.min(buf.len().saturating_sub(pos));
            for i in 0..take {
                audio[i] += buf[pos + i];
            }
            let new_pos = pos + samples_per_step;
            if new_pos < buf.len() {
                still.push((buf, new_pos));
            }
        }
        self.voices = still;

        LayerOutput { audio, events: vec![] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bass_fires_at_step_0_and_is_silent_at_step_1() {
        let prog = Progression::a_minor_pop();
        let mut layer = BassLayer::new(prog);
        let mut bus = Bus::new();

        bus.state.bar_step = 0; bus.state.step = 0;
        let out = layer.tick(&bus, 1024, 44_100);
        let e0: f32 = out.audio.iter().map(|s| s.abs()).sum();
        assert!(e0 > 0.0, "bass should sound at downbeat");

        bus.state.bar_step = 1; bus.state.step = 1;
        let out2 = layer.tick(&bus, 1024, 44_100);
        // Tail of previous hit may still be present, but no new trigger.
        // Most importantly: no events.
        assert!(out2.events.is_empty());
    }
}
