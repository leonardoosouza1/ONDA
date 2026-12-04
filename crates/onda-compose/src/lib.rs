//! ONDA Composer — algorithmic electronic music composition in pure Rust.
//!
//! Generates a loop from first principles: rhythm (Euclidean/backbeat),
//! harmony (tonal progressions on scales), melody (Markov on scale degrees),
//! and procedural synthesis (kick, sub, hat, lead, pad). No ML yet — that's
//! the next phase (small symbolic transformer trained in Burn on outputs
//! from this plus MusicGen teacher).
//!
//! Philosophy: *every note is a decision we can explain*. No black boxes.

pub mod arrangement;
pub mod compose;
pub mod harmony;
pub mod melody;
pub mod rhythm;
pub mod rng;
pub mod synth;

pub use arrangement::{default_arrangement, Section, VoiceMask};
pub use compose::{compose, CompositionParams, Vibe};
pub use harmony::{chord_progression, Key, Mode, Scale};
pub use melody::{generate_melody, generate_phrased_melody};
pub use rhythm::{euclidean, four_on_floor, humanize, Pattern};
pub use synth::{render_hihat, render_kick, render_lead, render_pad, render_sub};
