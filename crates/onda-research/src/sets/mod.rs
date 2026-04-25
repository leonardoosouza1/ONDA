//! Sets: palettes of sound producers (drumkit, harmony, timbre, melody, fx, ambient).

pub mod drumkit;
pub use drumkit::{DrumKit, render_kick, render_snare, render_hihat, render_clap};
pub mod harmony;
pub use harmony::{Chord, Progression};
pub mod timbre;
pub use timbre::TimbreSet;
pub mod melody;
pub use melody::{MelodySet, Scale, Note};
pub mod fx;
pub use fx::FxSet;
pub mod ambient;
pub use ambient::AmbientSet;
pub mod motif;
pub use motif::Motif;
