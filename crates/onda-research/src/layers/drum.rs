//! DrumLayer: owns DrumkitSet, follows Kick/Snare/HiHat patterns, publishes events,
//! adds fills every 4 bars and humanizes amplitudes.

use crate::bus::{Bus, Event, LayerId};
use crate::humanize::Humanizer;
use crate::layer::{Layer, LayerOutput};
use crate::patterns::{kick, snare, hihat, Pattern};
use crate::sets::drumkit::DrumKit;

pub struct DrumLayer {
    kit: DrumKit,
    kick_pat:  Box<dyn Pattern>,
    snare_pat: Box<dyn Pattern>,
    hihat_pat: Box<dyn Pattern>,
    humanizer: Humanizer,
    /// (sample_name, position, amp).
    voices: Vec<(&'static str, usize, f32)>,
}

impl DrumLayer {
    pub fn new(kit: DrumKit) -> Self {
        Self {
            kit,
            kick_pat:  Box::new(kick::FourOnFloor),
            snare_pat: Box::new(snare::Backbeat),
            hihat_pat: Box::new(hihat::Eighth),
            humanizer: Humanizer::new(0xD2_u64, 3.0, 0.12, 0.0),
            voices: Vec::new(),
        }
    }

    pub fn set_kick(&mut self, p: Box<dyn Pattern>)  { self.kick_pat  = p; }
    pub fn set_snare(&mut self, p: Box<dyn Pattern>) { self.snare_pat = p; }
    pub fn set_hihat(&mut self, p: Box<dyn Pattern>) { self.hihat_pat = p; }

    fn is_fill_bar(&self, bus: &Bus) -> bool {
        bus.state.bar > 0 && (bus.state.bar + 1) % 4 == 0
    }
}

impl Layer for DrumLayer {
    fn id(&self) -> LayerId { LayerId::Drum }

    fn tick(&mut self, bus: &Bus, samples_per_step: usize, _sr: u32) -> LayerOutput {
        let mut audio = vec![0.0f32; samples_per_step];
        let mut events = Vec::new();

        let bs = bus.state.bar_step;
        let fill = self.is_fill_bar(bus);

        // Snare: backbeat normally, descending fill on fill bar
        let snare_a = if fill {
            // Fill on second half of bar
            let fill_steps: [(usize, f32); 6] = [(8,0.6),(10,0.7),(12,0.8),(13,0.85),(14,0.9),(15,1.0)];
            fill_steps.iter().find(|(s, _)| *s == bs).map(|(_, a)| *a).unwrap_or(0.0)
        } else {
            self.snare_pat.amp_at(bs, bus)
        };

        // Kick: suppress during fill except step 0
        let kick_a = if fill {
            if bs == 0 { self.kick_pat.amp_at(bs, bus) } else { 0.0 }
        } else {
            self.kick_pat.amp_at(bs, bus)
        };

        // Hihat: 16ths during fill, normal otherwise
        let hihat_a = if fill {
            // Sixteenths
            1.0
        } else {
            self.hihat_pat.amp_at(bs, bus)
        };

        if kick_a > 0.0 {
            let amp = (kick_a * self.humanizer.amp_scale()).clamp(0.0, 1.5);
            self.voices.push(("kick", 0, amp));
            events.push(Event::KickFired { amp });
        }
        if snare_a > 0.0 {
            let amp = (snare_a * self.humanizer.amp_scale()).clamp(0.0, 1.5);
            self.voices.push(("snare", 0, amp));
            events.push(Event::SnareFired { amp });
        }
        if hihat_a > 0.0 {
            let amp = (hihat_a * self.humanizer.amp_scale()).clamp(0.0, 1.5);
            self.voices.push(("hihat", 0, amp));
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
