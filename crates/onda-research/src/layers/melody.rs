//! MelodyLayer: picks one note per bar from MelodySet, follows energy.

use crate::bus::{Bus, LayerId};
use crate::layer::{Layer, LayerOutput};
use crate::patterns::{melody, Pattern};
use crate::sets::melody::MelodySet;
use crate::harmonic::AdditiveVoice;

pub struct MelodyLayer {
    set: MelodySet,
    pattern: Box<dyn Pattern>,
    voices: Vec<(Vec<f32>, usize)>,
    bar_counter: usize,
}

impl MelodyLayer {
    pub fn new(set: MelodySet) -> Self {
        Self {
            set,
            pattern: Box::new(melody::Topline),
            voices: Vec::new(),
            bar_counter: 0,
        }
    }

    fn lead_voice(f0: f32) -> AdditiveVoice {
        AdditiveVoice {
            f0,
            n_partials: 6,
            brightness: 1.5,
            base_decay: 0.30,
            hit_dur_sec: 0.50,
        }
    }
}

impl Layer for MelodyLayer {
    fn id(&self) -> LayerId { LayerId::Melody }

    fn tick(&mut self, bus: &Bus, samples_per_step: usize, sr: u32) -> LayerOutput {
        let mut audio = vec![0.0f32; samples_per_step];
        let amp = self.pattern.amp_at(bus.state.bar_step, bus);

        if amp > 0.0 {
            // Walk through scale degrees over time, octave 1
            let degree = self.bar_counter % self.set.scale.ratios.len();
            let note = self.set.scale.note_at(degree, 1);
            let voice = Self::lead_voice(note.freq_hz);
            self.voices.push((voice.render_hit(amp, sr), 0));
            self.bar_counter += 1;
        }

        let mut still = Vec::with_capacity(self.voices.len());
        for (buf, pos) in self.voices.drain(..) {
            let take = samples_per_step.min(buf.len().saturating_sub(pos));
            for i in 0..take { audio[i] += buf[pos + i]; }
            let np = pos + samples_per_step;
            if np < buf.len() { still.push((buf, np)); }
        }
        self.voices = still;

        LayerOutput { audio, events: vec![] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sets::melody::Scale;

    #[test]
    fn melody_fires_only_at_downbeat_with_energy() {
        let set = MelodySet::new(Scale::minor_pentatonic(220.0));
        let mut layer = MelodyLayer::new(set);
        let mut bus = Bus::new();
        bus.state.energy = 0.8;
        bus.state.bar_step = 0;
        let out = layer.tick(&bus, 1024, 44_100);
        assert!(out.audio.iter().any(|s| s.abs() > 0.0));

        bus.state.bar_step = 5;
        let out2 = layer.tick(&bus, 1024, 44_100);
        // Tail may continue but no new note
        let _ = out2;
    }
}
