use crate::bus::Bus;
use crate::patterns::Pattern;

/// Fires only at the bar downbeat (chord boundary).
pub struct OnChordChange;
/// Fires once per section (energy-driven retrigger handled by layer).
pub struct Sustain;
/// Short stab on bar downbeat.
pub struct Stab;

impl Pattern for OnChordChange {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        if bar_step == 0 { 1.0 } else { 0.0 }
    }
    fn name(&self) -> &'static str { "pad.on_chord_change" }
}

impl Pattern for Sustain {
    fn amp_at(&self, bar_step: usize, bus: &Bus) -> f32 {
        // Retrigger only at start of section
        if bar_step == 0 && bus.state.bar_step == 0 && bus.state.beat == 0 { 1.0 } else { 0.0 }
    }
    fn name(&self) -> &'static str { "pad.sustain" }
}

impl Pattern for Stab {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        if bar_step == 0 { 0.8 } else { 0.0 }
    }
    fn name(&self) -> &'static str { "pad.stab" }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn on_chord_change_only_fires_at_downbeat() {
        let p = OnChordChange;
        let bus = Bus::new();
        assert_eq!(p.amp_at(0, &bus), 1.0);
        for s in 1..16 { assert_eq!(p.amp_at(s, &bus), 0.0); }
    }
}
