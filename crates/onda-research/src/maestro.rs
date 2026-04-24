//! Maestro: walks the Score, mutates Bus state, emits section events.

use crate::bus::{Bus, Event, SectionKind};
use crate::score::Score;

#[derive(Debug, Clone)]
pub struct Maestro {
    score: Score,
    last_section_idx: Option<usize>,
}

impl Maestro {
    pub fn new(score: Score) -> Self {
        Self { score, last_section_idx: None }
    }

    pub fn score(&self) -> &Score { &self.score }

    /// Update Bus.state for global step `step` (16th-note grid).
    /// Publishes SectionChanged on transitions and DropImminent 1 bar before Drop.
    pub fn update(&mut self, bus: &mut Bus, step: usize) {
        let bar = step / 16;
        let bar_step = step % 16;
        let beat = bar_step / 4;

        let total_bars = self.score.total_bars();
        if bar >= total_bars {
            // Past end: keep state frozen on last section
            return;
        }

        let (idx, section) = self.score.section_at_bar(bar);
        let section_start = self.score.section_start_bar(idx);
        let section_kind = section.kind;
        let (e0, e1) = section.energy_curve;
        let bars_in = (bar - section_start) as f32;
        let total_in = section.bars as f32;
        let frac = if total_in > 1.0 { bars_in / (total_in - 1.0) } else { 0.0 };
        let energy = e0 + (e1 - e0) * frac.clamp(0.0, 1.0);

        // Detect section transition
        if self.last_section_idx != Some(idx) {
            if let Some(prev_idx) = self.last_section_idx {
                let from = self.score.sections[prev_idx].kind;
                bus.publish(Event::SectionChanged { from, to: section_kind });
            }
            self.last_section_idx = Some(idx);
        }

        // Anticipation: 1 bar before next Drop, emit DropImminent
        if bar + 1 < total_bars {
            let (next_idx, next_section) = self.score.section_at_bar(bar + 1);
            if next_idx != idx && next_section.kind == SectionKind::Drop {
                bus.publish(Event::DropImminent { in_bars: 1 });
            }
        }

        bus.state.bar = bar;
        bus.state.beat = beat;
        bus.state.step = step;
        bus.state.bar_step = bar_step;
        bus.state.section = section_kind;
        bus.state.energy = energy;
        // density tracks energy as a v1 simplification; can decouple later
        bus.state.density = energy;
    }

    /// Returns whether `layer` is active in the current section.
    pub fn is_active(&self, bus: &Bus, layer: crate::bus::LayerId) -> bool {
        if bus.state.bar >= self.score.total_bars() { return false; }
        let (_, section) = self.score.section_at_bar(bus.state.bar);
        section.active_layers.contains(&layer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::{Bus, Event, SectionKind};
    use crate::score::Score;

    #[test]
    fn maestro_advances_section_at_boundary() {
        let score = Score::default_edm();
        let mut maestro = Maestro::new(score);
        let mut bus = Bus::new();

        // Step 0 (bar 0) → Intro
        maestro.update(&mut bus, 0);
        assert_eq!(bus.state.section, SectionKind::Intro);

        // Step at bar 8 (8 * 16 = 128) → Build
        maestro.update(&mut bus, 8 * 16);
        assert_eq!(bus.state.section, SectionKind::Build);
    }

    #[test]
    fn maestro_publishes_section_changed_on_transition() {
        let score = Score::default_edm();
        let mut maestro = Maestro::new(score);
        let mut bus = Bus::new();

        maestro.update(&mut bus, 0);
        bus.advance_tick();
        // Cross into Build
        maestro.update(&mut bus, 8 * 16);
        bus.advance_tick();
        let sc = bus.events_this_tick().iter().any(|e|
            matches!(e, Event::SectionChanged { to: SectionKind::Build, .. }));
        assert!(sc, "should have SectionChanged event");
    }

    #[test]
    fn energy_interpolates_within_section() {
        let score = Score::default_edm();
        let mut maestro = Maestro::new(score);
        let mut bus = Bus::new();

        // Build section: bars 8..16, energy 0.4 → 0.9
        maestro.update(&mut bus, 8 * 16);   // bar 8 (start of Build)
        let e_start = bus.state.energy;
        maestro.update(&mut bus, 15 * 16);  // last bar of Build
        let e_end = bus.state.energy;
        assert!(e_start < e_end);
        assert!((e_start - 0.4).abs() < 0.05);
        assert!(e_end > 0.85);
    }
}
