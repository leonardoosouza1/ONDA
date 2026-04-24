//! Melody: scales, motifs, note picker.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Note {
    pub freq_hz: f32,
}

#[derive(Debug, Clone)]
pub struct Scale {
    pub root_hz: f32,
    /// Frequency ratios above root, e.g. minor pentatonic = [1, 6/5, 4/3, 3/2, 9/5].
    pub ratios: Vec<f32>,
}

impl Scale {
    pub fn minor_pentatonic(root_hz: f32) -> Self {
        Self { root_hz, ratios: vec![1.0, 6.0/5.0, 4.0/3.0, 3.0/2.0, 9.0/5.0] }
    }

    pub fn note_at(&self, degree: usize, octave: i32) -> Note {
        let r = self.ratios[degree % self.ratios.len()];
        let oct_mul = 2f32.powi(octave);
        Note { freq_hz: self.root_hz * r * oct_mul }
    }
}

#[derive(Debug, Clone)]
pub struct MelodySet {
    pub scale: Scale,
}

impl MelodySet {
    pub fn new(scale: Scale) -> Self { Self { scale } }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pentatonic_has_5_notes() {
        let s = Scale::minor_pentatonic(220.0);
        assert_eq!(s.ratios.len(), 5);
        assert!((s.note_at(0, 0).freq_hz - 220.0).abs() < 1e-3);
    }

    #[test]
    fn octave_doubles_frequency() {
        let s = Scale::minor_pentatonic(220.0);
        let lo = s.note_at(0, 0).freq_hz;
        let hi = s.note_at(0, 1).freq_hz;
        assert!((hi / lo - 2.0).abs() < 1e-3);
    }
}
