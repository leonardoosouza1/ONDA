//! Symphony: assembles Maestro + Bus + Layers and drives the render loop.

use crate::bus::Bus;
use crate::maestro::Maestro;
use crate::score::Score;

/// Run a headless tick loop (no audio yet). Returns the final bar count visited.
pub fn run_headless(score: Score) -> usize {
    let mut maestro = Maestro::new(score.clone());
    let mut bus = Bus::new();
    let total_steps = score.total_bars() * 16;
    for step in 0..total_steps {
        maestro.update(&mut bus, step);
        bus.advance_tick();
    }
    bus.state.bar
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headless_loop_walks_full_score() {
        let score = Score::default_edm();
        let last_bar = run_headless(score);
        assert_eq!(last_bar, 63); // 64 bars total, last visited = 63
    }
}
