//! DrumLayer: owns DrumkitSet, follows Kick/Snare/HiHat patterns, publishes events,
//! adds fills every 4 bars and humanizes amplitudes (role-aware).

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
    /// Per-voice humanization: kick is tightest (no timing jitter), hihat carries the groove.
    kick_h:  Humanizer,
    snare_h: Humanizer,
    hihat_h: Humanizer,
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
            // Kick: rock solid on grid, ±5% amp (very subtle)
            kick_h:  Humanizer::new(0xD2_01_u64, 0.0, 0.05, 0.0),
            // Snare: tiny ±2ms timing, ±8% amp
            snare_h: Humanizer::new(0xD2_02_u64, 2.0, 0.08, 0.0),
            // Hihat: groove lives here — keep ±5ms jitter, ±15% amp, swing
            hihat_h: Humanizer::new(0xD2_03_u64, 5.0, 0.15, 0.08),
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

        // Snare: backbeat normally; sparser fill on fill bar
        let snare_a = if fill {
            // Sparser fill: only 4 hits, with a softer ramp
            let fill_steps: [(usize, f32); 4] = [(10,0.5),(12,0.7),(14,0.85),(15,0.95)];
            fill_steps.iter().find(|(s, _)| *s == bs).map(|(_, a)| *a).unwrap_or(0.0)
        } else {
            self.snare_pat.amp_at(bs, bus)
        };

        // Kick: keep step 0 of fill bar; suppress on 4, 8, 12 (let snare fill carry it)
        let kick_a = if fill {
            match bs {
                0 => self.kick_pat.amp_at(bs, bus),
                4 | 8 | 12 => 0.0,
                _ => self.kick_pat.amp_at(bs, bus),
            }
        } else {
            self.kick_pat.amp_at(bs, bus)
        };

        // Hihat: 16ths during fill, normal otherwise
        let hihat_a = if fill {
            1.0
        } else {
            self.hihat_pat.amp_at(bs, bus)
        };

        if kick_a > 0.0 {
            let amp = (kick_a * self.kick_h.amp_scale()).clamp(0.0, 1.5);
            self.voices.push(("kick", 0, amp));
            events.push(Event::KickFired { amp });
        }
        if snare_a > 0.0 {
            let amp = (snare_a * self.snare_h.amp_scale()).clamp(0.0, 1.5);
            self.voices.push(("snare", 0, amp));
            events.push(Event::SnareFired { amp });
        }
        if hihat_a > 0.0 {
            let amp = (hihat_a * self.hihat_h.amp_scale()).clamp(0.0, 1.5);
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
