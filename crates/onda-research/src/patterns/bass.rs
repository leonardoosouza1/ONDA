use crate::bus::Bus;
use crate::patterns::Pattern;

pub struct RootOnDownbeat;
pub struct Walking;

impl Pattern for RootOnDownbeat {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        match bar_step { 0 | 8 => 1.0, 4 | 12 => 0.7, _ => 0.0 }
    }
    fn name(&self) -> &'static str { "bass.root_on_downbeat" }
}

impl Pattern for Walking {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        if bar_step % 4 == 0 { 1.0 } else if bar_step % 2 == 0 { 0.5 } else { 0.0 }
    }
    fn name(&self) -> &'static str { "bass.walking" }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn root_on_downbeat_fires_on_1_and_3() {
        let p = RootOnDownbeat;
        let bus = Bus::new();
        assert!(p.amp_at(0, &bus) > 0.9);
        assert!(p.amp_at(8, &bus) > 0.9);
    }
}
