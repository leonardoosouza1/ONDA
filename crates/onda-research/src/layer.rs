//! Layer: stateful agent that owns a Set + Pattern, listens to Bus, emits audio + events.

use crate::bus::{Bus, Event, LayerId};

#[derive(Debug, Clone, Default)]
pub struct LayerOutput {
    /// Audio samples produced this tick (length = samples_per_step).
    pub audio: Vec<f32>,
    /// Events to publish to the Bus (visible next tick).
    pub events: Vec<Event>,
}

pub trait Layer: Send {
    fn id(&self) -> LayerId;
    /// Called once per 16th-note tick. `samples_per_step` is the audio frame size.
    fn tick(&mut self, bus: &Bus, samples_per_step: usize, sr: u32) -> LayerOutput;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyLayer;
    impl Layer for DummyLayer {
        fn id(&self) -> LayerId { LayerId::Drum }
        fn tick(&mut self, _bus: &Bus, samples_per_step: usize, _sr: u32) -> LayerOutput {
            LayerOutput { audio: vec![0.5; samples_per_step], events: vec![] }
        }
    }

    #[test]
    fn dummy_layer_outputs_silence_buffer() {
        let mut l = DummyLayer;
        let bus = Bus::new();
        let out = l.tick(&bus, 100, 44_100);
        assert_eq!(out.audio.len(), 100);
        assert!(out.audio.iter().all(|&s| s == 0.5));
    }
}
