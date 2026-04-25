use crate::bus::Bus;
use crate::patterns::Pattern;

pub struct Backbeat;
pub struct Trap;

impl Pattern for Backbeat {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        if matches!(bar_step, 4 | 12) { 1.0 } else { 0.0 }
    }
    fn name(&self) -> &'static str { "snare.backbeat" }
}

impl Pattern for Trap {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        match bar_step { 4 | 12 => 1.0, 10 | 14 => 0.6, _ => 0.0 }
    }
    fn name(&self) -> &'static str { "snare.trap" }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn backbeat_fires_on_2_and_4() {
        let p = Backbeat;
        let bus = Bus::new();
        assert_eq!(p.amp_at(0,  &bus), 0.0);
        assert_eq!(p.amp_at(4,  &bus), 1.0);
        assert_eq!(p.amp_at(12, &bus), 1.0);
    }
}
