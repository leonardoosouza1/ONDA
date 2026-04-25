//! DrumLayer: owns DrumkitSet, follows Kick/Snare/HiHat patterns, publishes events.

use crate::bus::{Bus, Event, LayerId};
use crate::layer::{Layer, LayerOutput};
use crate::patterns::{kick, snare, hihat, Pattern};
use crate::sets::drumkit::DrumKit;

pub struct DrumLayer {
    kit: DrumKit,
    kick_pat:  Box<dyn Pattern>,
    snare_pat: Box<dyn Pattern>,
    hihat_pat: Box<dyn Pattern>,
    /// Sample-position cursor inside the kit samples for currently sounding hits.
    /// Each entry: (sample_buf, position).
    voices: Vec<(&'static str, usize, f32)>,
}

impl DrumLayer {
    pub fn new(kit: DrumKit) -> Self {
        Self {
            kit,
            kick_pat:  Box::new(kick::FourOnFloor),
            snare_pat: Box::new(snare::Backbeat),
            hihat_pat: Box::new(hihat::Eighth),
            voices: Vec::new(),
        }
    }

    pub fn set_kick(&mut self, p: Box<dyn Pattern>)  { self.kick_pat  = p; }
    pub fn set_snare(&mut self, p: Box<dyn Pattern>) { self.snare_pat = p; }
    pub fn set_hihat(&mut self, p: Box<dyn Pattern>) { self.hihat_pat = p; }
}

impl Layer for DrumLayer {
    fn id(&self) -> LayerId { LayerId::Drum }

    fn tick(&mut self, bus: &Bus, samples_per_step: usize, _sr: u32) -> LayerOutput {
        let mut audio = vec![0.0f32; samples_per_step];
        let mut events = Vec::new();

        let bs = bus.state.bar_step;
        let kick_a  = self.kick_pat.amp_at(bs, bus);
        let snare_a = self.snare_pat.amp_at(bs, bus);
        let hihat_a = self.hihat_pat.amp_at(bs, bus);

        if kick_a > 0.0 {
            self.voices.push(("kick", 0, kick_a));
            events.push(Event::KickFired { amp: kick_a });
        }
        if snare_a > 0.0 {
            self.voices.push(("snare", 0, snare_a));
            events.push(Event::SnareFired { amp: snare_a });
        }
        if hihat_a > 0.0 {
            self.voices.push(("hihat", 0, hihat_a));
            events.push(Event::HiHatFired);
        }

        // Advance all sounding voices into this frame
        let mut still_sounding = Vec::with_capacity(self.voices.len());
        for (name, pos, amp) in self.voices.drain(..) {
            let sample: &[f32] = match name {
                "kick"  => &self.kit.kick,
                "snare" => &self.kit.snare,
                "hihat" => &self.kit.hihat,
                _       => continue,
            };
            let take = samples_per_step.min(sample.len().saturating_sub(pos));
            for i in 0..take {
                audio[i] += amp * sample[pos + i];
            }
            let new_pos = pos + samples_per_step;
            if new_pos < sample.len() {
                still_sounding.push((name, new_pos, amp));
            }
        }
        self.voices = still_sounding;

        LayerOutput { audio, events }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step_bus(bar_step: usize) -> Bus {
        let mut b = Bus::new();
        b.state.bar_step = bar_step;
        b
    }

    #[test]
    fn drum_layer_publishes_kick_event_at_step_0() {
        let kit = DrumKit::build(44_100);
        let mut layer = DrumLayer::new(kit);
        let bus = step_bus(0);
        let out = layer.tick(&bus, 1024, 44_100);
        assert!(out.events.iter().any(|e| matches!(e, Event::KickFired { .. })));
        assert!(out.audio.iter().any(|s| s.abs() > 0.0));
    }

    #[test]
    fn drum_layer_silent_off_pattern_steps() {
        let kit = DrumKit::build(44_100);
        let mut layer = DrumLayer::new(kit);
        let bus = step_bus(1); // FourOnFloor + Backbeat + Eighth all silent at step 1
        let out = layer.tick(&bus, 1024, 44_100);
        assert!(out.events.is_empty());
        assert!(out.audio.iter().all(|s| s.abs() < 1e-6));
    }
}
