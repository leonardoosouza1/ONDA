//! PadLayer: triad voicing on chord changes, sidechain ducks on KickFired.

use crate::bus::{Bus, Event, LayerId};
use crate::layer::{Layer, LayerOutput};
use crate::patterns::{pad, Pattern};
use crate::sets::harmony::Progression;
use crate::saw::SawVoice;

pub struct PadLayer {
    progression: Progression,
    pattern: Box<dyn Pattern>,
    voices: Vec<(Vec<f32>, usize)>,
    /// Sidechain envelope state: 1.0 = no duck, drops on kick, recovers exp.
    sidechain: f32,
    sidechain_alpha: f32, // computed once from tau
    sidechain_floor: f32,
}

impl PadLayer {
    pub fn new(progression: Progression, sr: u32) -> Self {
        let tau = 0.250f32;
        Self {
            progression,
            pattern: Box::new(pad::OnChordChange),
            voices: Vec::new(),
            sidechain: 1.0,
            sidechain_alpha: (-1.0 / (tau * sr as f32)).exp(),
            sidechain_floor: 0.35,
        }
    }

    pub fn set_pattern(&mut self, p: Box<dyn Pattern>) { self.pattern = p; }
    pub fn set_progression(&mut self, p: Progression) { self.progression = p; }

    fn pad_voice(f0: f32, dur_sec: f32, detune_cents: f32) -> SawVoice {
        SawVoice {
            f0,
            n_harmonics: 16,
            detune_cents,
            attack_sec: 0.40,
            decay_sec: 1.5,
            hit_dur_sec: dur_sec,
            vibrato_cents: 8.0,
            vibrato_hz: 0.6,
            lp_start_hz: 1500.0,
            lp_end_hz: 800.0,
        }
    }
}

impl Layer for PadLayer {
    fn id(&self) -> LayerId { LayerId::Pad }

    fn tick(&mut self, bus: &Bus, samples_per_step: usize, sr: u32) -> LayerOutput {
        let mut audio = vec![0.0f32; samples_per_step];
        let amp = self.pattern.amp_at(bus.state.bar_step, bus);

        if amp > 0.0 {
            let chord = self.progression.chord_at_step(bus.state.step);
            // Render full triad sustained 2 bars, alternating detune across notes
            let dur = 2.0 * 4.0 * 60.0 / 128.0; // 2 bars at 128 BPM (approx; v1)
            let detunes = [-5.0, 0.0, 5.0];
            for (i, &f) in chord.triad.iter().enumerate() {
                let voice = Self::pad_voice(f, dur, detunes[i % detunes.len()]);
                let buf = voice.render_hit(amp / 3.0, sr);
                self.voices.push((buf, 0));
            }
        }

        // Sidechain: kick events drop the envelope, then it recovers
        let kick_amp = bus.events_this_tick().iter().find_map(|e| match e {
            Event::KickFired { amp } => Some(*amp), _ => None,
        });
        if let Some(k) = kick_amp {
            let dip = (1.0 - 0.65 * k).max(self.sidechain_floor);
            self.sidechain = self.sidechain.min(dip);
        }

        // Per-sample mix with smooth recovery
        let mut still = Vec::with_capacity(self.voices.len());
        for (buf, pos) in self.voices.drain(..) {
            let take = samples_per_step.min(buf.len().saturating_sub(pos));
            for i in 0..take {
                audio[i] += buf[pos + i] * self.sidechain;
                // Recover sidechain across the frame
                self.sidechain = 1.0 - (1.0 - self.sidechain) * self.sidechain_alpha;
                if self.sidechain > 1.0 { self.sidechain = 1.0; }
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
    fn pad_responds_to_kick_event_via_sidechain() {
        let prog = Progression::a_minor_pop();
        let mut layer = PadLayer::new(prog, 44_100);
        let mut bus = Bus::new();
        bus.state.bar_step = 0;

        // First trigger pad
        let _ = layer.tick(&bus, 1024, 44_100);

        // Kick event arrives next tick
        bus.publish(Event::KickFired { amp: 1.0 });
        bus.advance_tick();
        bus.state.bar_step = 1;
        let _ = layer.tick(&bus, 1024, 44_100);
        // After kick, sidechain should be < 1.0
        assert!(layer.sidechain < 1.0);
    }
}
