use crate::bus::{Bus, Event};
use crate::patterns::Pattern;

/// Fires when a DropImminent event arrived this tick.
pub struct RiseToDrop;

impl Pattern for RiseToDrop {
    fn amp_at(&self, bar_step: usize, bus: &Bus) -> f32 {
        if bar_step != 0 { return 0.0; }
        if bus.events_this_tick().iter().any(|e| matches!(e, Event::DropImminent { .. })) {
            1.0
        } else { 0.0 }
    }
    fn name(&self) -> &'static str { "fx.rise_to_drop" }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::Bus;
    #[test]
    fn rise_to_drop_only_with_event() {
        let p = RiseToDrop;
        let mut bus = Bus::new();
        assert_eq!(p.amp_at(0, &bus), 0.0);
        bus.publish(Event::DropImminent { in_bars: 1 });
        bus.advance_tick();
        assert_eq!(p.amp_at(0, &bus), 1.0);
    }
}
