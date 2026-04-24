//! Bus: shared musical state + event channel.

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionKind {
    Intro,
    Verse,
    Build,
    Drop,
    Breakdown,
    Outro,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerId {
    Drum,
    Bass,
    Pad,
    Melody,
    Fx,
    Ambient,
}

impl LayerId {
    pub fn as_str(self) -> &'static str {
        match self {
            LayerId::Drum    => "drum",
            LayerId::Bass    => "bass",
            LayerId::Pad     => "pad",
            LayerId::Melody  => "melody",
            LayerId::Fx      => "fx",
            LayerId::Ambient => "ambient",
        }
    }
}

#[derive(Debug, Clone)]
pub struct MusicalState {
    pub bar: usize,
    pub beat: usize,
    pub step: usize,           // 16th-note global step
    pub bar_step: usize,       // 0..16 within current bar
    pub section: SectionKind,
    pub energy: f32,           // 0..1
    pub tension: f32,          // 0..1
    pub density: f32,          // 0..1
    pub external_energy: f32,  // reserved for mic/MIDI; 0.0 in v1
}

impl Default for MusicalState {
    fn default() -> Self {
        Self {
            bar: 0,
            beat: 0,
            step: 0,
            bar_step: 0,
            section: SectionKind::Intro,
            energy: 0.0,
            tension: 0.0,
            density: 0.0,
            external_energy: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Event {
    KickFired { amp: f32 },
    SnareFired { amp: f32 },
    HiHatFired,
    ChordChanged,
    SectionChanged { from: SectionKind, to: SectionKind },
    DropImminent { in_bars: usize },
    PhrasePeaked { layer: LayerId },
}

#[derive(Debug, Clone)]
pub struct Bus {
    pub state: MusicalState,
    /// Events visible to layers this tick (published last tick).
    visible: Vec<Event>,
    /// Events queued by layers this tick (visible next tick).
    queued: Vec<Event>,
}

impl Bus {
    pub fn new() -> Self {
        Self {
            state: MusicalState::default(),
            visible: Vec::new(),
            queued: Vec::new(),
        }
    }

    pub fn publish(&mut self, ev: Event) {
        self.queued.push(ev);
    }

    pub fn events_this_tick(&self) -> &[Event] {
        &self.visible
    }

    /// Promote queued → visible. Call once per tick.
    pub fn advance_tick(&mut self) {
        self.visible.clear();
        std::mem::swap(&mut self.visible, &mut self.queued);
    }
}

impl Default for Bus {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn musical_state_default_is_quiet() {
        let s = MusicalState::default();
        assert_eq!(s.bar, 0);
        assert_eq!(s.step, 0);
        assert_eq!(s.section, SectionKind::Intro);
        assert!((s.energy - 0.0).abs() < 1e-6);
    }

    #[test]
    fn layer_id_roundtrip() {
        let id = LayerId::Drum;
        assert_eq!(id.as_str(), "drum");
    }

    #[test]
    fn bus_dispatches_events_next_tick() {
        let mut bus = Bus::new();
        bus.publish(Event::KickFired { amp: 1.0 });
        assert_eq!(bus.events_this_tick().len(), 0); // not yet visible
        bus.advance_tick();
        assert_eq!(bus.events_this_tick().len(), 1);
        matches!(bus.events_this_tick()[0], Event::KickFired { .. });
    }
}
