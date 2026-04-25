//! FxLayer: fires risers/impacts in response to Bus events.

use crate::bus::{Bus, Event, LayerId, SectionKind};
use crate::layer::{Layer, LayerOutput};
use crate::sets::fx::FxSet;

pub struct FxLayer {
    set: FxSet,
    voices: Vec<(Vec<f32>, usize)>,
}

impl FxLayer {
    pub fn new(set: FxSet) -> Self { Self { set, voices: Vec::new() } }
}

impl Layer for FxLayer {
    fn id(&self) -> LayerId { LayerId::Fx }

    fn tick(&mut self, bus: &Bus, samples_per_step: usize, _sr: u32) -> LayerOutput {
        let mut audio = vec![0.0f32; samples_per_step];

        for ev in bus.events_this_tick() {
            match ev {
                Event::DropImminent { .. } => {
                    self.voices.push((self.set.riser_2bar.clone(), 0));
                }
                Event::SectionChanged { to: SectionKind::Drop, .. } => {
                    self.voices.push((self.set.impact.clone(), 0));
                }
                _ => {}
            }
        }

        let mut still = Vec::with_capacity(self.voices.len());
        for (buf, pos) in self.voices.drain(..) {
            let take = samples_per_step.min(buf.len().saturating_sub(pos));
            for i in 0..take { audio[i] += buf[pos + i] * 0.20; }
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

    #[test]
    fn fx_layer_fires_riser_on_drop_imminent() {
        let set = FxSet::build(44_100, 128.0);
        let mut layer = FxLayer::new(set);
        let mut bus = Bus::new();
        bus.publish(Event::DropImminent { in_bars: 1 });
        bus.advance_tick();
        let out = layer.tick(&bus, 1024, 44_100);
        assert!(out.audio.iter().any(|s| s.abs() > 0.0));
    }
}
