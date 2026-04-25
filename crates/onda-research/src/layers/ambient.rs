//! AmbientLayer: pre-rendered drone played continuously, gain follows energy.

use crate::bus::{Bus, LayerId};
use crate::layer::{Layer, LayerOutput};
use crate::sets::ambient::AmbientSet;

pub struct AmbientLayer {
    set: AmbientSet,
    cursor: usize,
}

impl AmbientLayer {
    pub fn new(set: AmbientSet) -> Self { Self { set, cursor: 0 } }
}

impl Layer for AmbientLayer {
    fn id(&self) -> LayerId { LayerId::Ambient }

    fn tick(&mut self, bus: &Bus, samples_per_step: usize, _sr: u32) -> LayerOutput {
        let mut audio = vec![0.0f32; samples_per_step];
        // Gain inversely proportional to energy: ambient sits more in calm sections
        let gain = 0.30 * (1.2 - bus.state.energy).clamp(0.0, 1.0);
        for i in 0..samples_per_step {
            let idx = (self.cursor + i) % self.set.drone.len();
            audio[i] = gain * self.set.drone[idx];
        }
        self.cursor = (self.cursor + samples_per_step) % self.set.drone.len();
        LayerOutput { audio, events: vec![] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambient_louder_in_low_energy() {
        let set = AmbientSet::build(2.0, 110.0, 22_050);
        let mut layer = AmbientLayer::new(set);

        let mut quiet_bus = Bus::new();
        quiet_bus.state.energy = 0.0;
        let q = layer.tick(&quiet_bus, 256, 22_050);
        let qe: f32 = q.audio.iter().map(|s| s.abs()).sum();

        let mut loud_bus = Bus::new();
        loud_bus.state.energy = 1.0;
        let l = layer.tick(&loud_bus, 256, 22_050);
        let le: f32 = l.audio.iter().map(|s| s.abs()).sum();

        assert!(qe > le, "ambient should be louder when energy is low ({} vs {})", qe, le);
    }
}
