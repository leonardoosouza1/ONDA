use crate::bus::Bus;
use crate::patterns::Pattern;

pub struct Eighth;
pub struct Sixteenth;

impl Pattern for Eighth {
    fn amp_at(&self, bar_step: usize, _bus: &Bus) -> f32 {
        if bar_step % 2 == 0 {
            if matches!(bar_step, 0|4|8|12) { 0.9 } else { 0.7 }
        } else { 0.0 }
    }
    fn name(&self) -> &'static str { "hihat.eighth" }
}

impl Pattern for Sixteenth {
    fn amp_at(&self, bar_step: usize, bus: &Bus) -> f32 {
        // Density-modulated: full energy at high density, sparser at low
        let base = if matches!(bar_step, 0|4|8|12) { 0.9 } else { 0.6 };
        base * (0.4 + 0.6 * bus.state.density)
    }
    fn name(&self) -> &'static str { "hihat.sixteenth" }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eighth_only_fires_on_even_steps() {
        let p = Eighth;
        let bus = Bus::new();
        for s in 0..16 {
            let a = p.amp_at(s, &bus);
            if s % 2 == 0 { assert!(a > 0.5); } else { assert_eq!(a, 0.0); }
        }
    }
}
