//! Layers: stateful agents (one per voice family).

pub mod drum;
pub use drum::DrumLayer;

pub mod bass;
pub use bass::BassLayer;

pub mod pad;
pub use pad::PadLayer;

pub mod melody;
pub use melody::MelodyLayer;

pub mod fx;
pub use fx::FxLayer;

pub mod ambient;
pub use ambient::AmbientLayer;
