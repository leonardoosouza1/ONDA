use crate::bus::Bus;
use crate::patterns::Pattern;

/// One note per bar at the downbeat. Layer chooses pitch from MelodySet.
pub struct Topline;
/// Arpeggiate every 16th of the bar.
pub struct Arp;

impl Pattern for Topline {
    fn amp_at(&self, bar_step: usize, bus: &Bus) -> f32 {
        if bar_step == 0 { 0.4 + 0.6 * bus.state.energy } else { 0.0 }
    }
    fn name(&self) -> &'static str { "melody.topline" }
}

impl Pattern for Arp {
    fn amp_at(&self, _bar_step: usize, bus: &Bus) -> f32 {
        0.5 * bus.state.density
    }
    fn name(&self) -> &'static str { "melody.arp" }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn topline_only_fires_at_downbeat() {
        let p = Topline;
        let bus = Bus::new();
        assert!(p.amp_at(0, &bus) > 0.0);
        for s in 1..16 { assert_eq!(p.amp_at(s, &bus), 0.0); }
    }
}
