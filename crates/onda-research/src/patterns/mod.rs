//! Patterns: first-class structural templates per layer family.
//!
//! A Pattern decides WHERE in the bar a layer fires (amp_at) and optionally
//! WHICH note (note_at). Layers blend Pattern output with their own learned
//! state via an `obedience` parameter.

use crate::bus::Bus;
use crate::sets::Note;

pub mod kick;
pub mod snare;
pub mod hihat;
pub mod pad;
pub mod bass;
pub mod melody;
pub mod fx;

/// A pattern responds at each 16th-note step.
pub trait Pattern: Send + Sync {
    /// Amplitude in [0, 1] for this step in the bar (0..16).
    fn amp_at(&self, bar_step: usize, bus: &Bus) -> f32;
    /// Optional note (only used by pitched-pattern wrappers).
    fn note_at(&self, _bar_step: usize, _bus: &Bus) -> Option<Note> { None }
    fn name(&self) -> &'static str;
}

#[cfg(test)]
mod tests {
    // Trait-only file; concrete tests live in submodules.
}
