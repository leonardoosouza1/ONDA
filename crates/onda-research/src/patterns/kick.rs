//! Kick patterns: 4-on-floor, half-time, broken-beat.

use crate::bus::Bus;
use crate::patterns::Pattern;

pub struct FourOnFloor;
pub struct HalfTime;
pub struct BrokenBeat;

impl Pattern for FourOnFloor {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        if matches!(bar_step, 0 | 4 | 8 | 12) { 1.0 } else { 0.0 }
    }
    fn name(&self) -> &'static str { "kick.four_on_floor" }
}

impl Pattern for HalfTime {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        if matches!(bar_step, 0 | 8) { 1.0 } else { 0.0 }
    }
    fn name(&self) -> &'static str { "kick.half_time" }
}

impl Pattern for BrokenBeat {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        match bar_step { 0 | 8 => 1.0, 3 | 11 => 0.7, _ => 0.0 }
    }
    fn name(&self) -> &'static str { "kick.broken_beat" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_on_floor_fires_on_quarters() {
        let p = FourOnFloor;
        let bus = Bus::new();
        for s in 0..16 {
            let a = p.amp_at(s, &bus);
            if matches!(s, 0|4|8|12) { assert!(a > 0.9, "step {} should fire", s); }
            else                     { assert!(a < 0.01, "step {} should be silent", s); }
        }
    }
}
