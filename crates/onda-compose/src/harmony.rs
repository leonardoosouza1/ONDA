//! Harmony: keys, scales, chord progressions.
//!
//! MIDI note numbers: 69 = A4 = 440Hz. Semitone = 1 integer unit.
//! `midi_to_hz(n) = 440 * 2^((n-69)/12)`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    C = 0,
    Db = 1,
    D = 2,
    Eb = 3,
    E = 4,
    F = 5,
    Gb = 6,
    G = 7,
    Ab = 8,
    A = 9,
    Bb = 10,
    B = 11,
}

impl Key {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "C" => Some(Self::C),
            "C#" | "Db" => Some(Self::Db),
            "D" => Some(Self::D),
            "D#" | "Eb" => Some(Self::Eb),
            "E" => Some(Self::E),
            "F" => Some(Self::F),
            "F#" | "Gb" => Some(Self::Gb),
            "G" => Some(Self::G),
            "G#" | "Ab" => Some(Self::Ab),
            "A" => Some(Self::A),
            "A#" | "Bb" => Some(Self::Bb),
            "B" => Some(Self::B),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Natural minor (Aeolian) — the workhorse of dark/melancholic electronic music.
    Minor,
    /// Major (Ionian) — bright, happy.
    Major,
    /// Dorian — minor with raised 6th, gives a classic house/soul feel.
    Dorian,
    /// Phrygian — minor with lowered 2nd, eastern/tense.
    Phrygian,
}

impl Mode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "minor" | "min" | "aeolian" | "m" => Some(Self::Minor),
            "major" | "maj" | "ionian" => Some(Self::Major),
            "dorian" | "dor" => Some(Self::Dorian),
            "phrygian" | "phryg" | "phr" => Some(Self::Phrygian),
            _ => None,
        }
    }

    /// Interval pattern in semitones from the root (7 notes).
    pub fn intervals(self) -> [i32; 7] {
        match self {
            Mode::Major => [0, 2, 4, 5, 7, 9, 11],
            Mode::Minor => [0, 2, 3, 5, 7, 8, 10],
            Mode::Dorian => [0, 2, 3, 5, 7, 9, 10],
            Mode::Phrygian => [0, 1, 3, 5, 7, 8, 10],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Scale {
    pub key: Key,
    pub mode: Mode,
}

impl Scale {
    pub fn new(key: Key, mode: Mode) -> Self {
        Scale { key, mode }
    }

    /// MIDI note for the `degree`-th scale degree at octave `oct` (0 = middle).
    /// Degrees are 0-indexed: 0 = tonic, 1 = 2nd, 2 = 3rd, etc.
    /// Negative degrees or degrees ≥ 7 wrap to other octaves.
    pub fn degree_to_midi(&self, degree: i32, oct: i32) -> i32 {
        let intervals = self.mode.intervals();
        let span = 7;
        let mut d = degree;
        let mut o = oct;
        while d < 0 {
            d += span;
            o -= 1;
        }
        while d >= span {
            d -= span;
            o += 1;
        }
        let root = 60 + self.key as i32; // C4 = 60
        root + intervals[d as usize] + 12 * o
    }

    /// Build a triad chord on the given scale degree (root, third, fifth).
    /// Returns 3 MIDI notes.
    pub fn triad(&self, degree: i32, oct: i32) -> [i32; 3] {
        [
            self.degree_to_midi(degree, oct),
            self.degree_to_midi(degree + 2, oct),
            self.degree_to_midi(degree + 4, oct),
        ]
    }
}

/// Convert MIDI note number → frequency in Hz.
#[inline]
pub fn midi_to_hz(midi: i32) -> f32 {
    440.0 * 2f32.powf((midi as f32 - 69.0) / 12.0)
}

/// A chord progression as a sequence of scale degrees (0-indexed: 0=I, 5=vi).
#[derive(Debug, Clone)]
pub struct Progression {
    pub degrees: Vec<i32>,
}

/// Pick a progression given the mode. These are hand-picked classics.
pub fn chord_progression(mode: Mode, bars: u32) -> Progression {
    // Scale degrees (1-7 in music theory; here 0-6).
    // Each tuple is a 4-chord loop that repeats.
    let cycle: Vec<i32> = match mode {
        // Minor key staples: i-VI-III-VII (Am-F-C-G), i-iv-VII-III, i-VII-VI-V.
        Mode::Minor => vec![0, 5, 2, 6], // i-VI-III-VII
        Mode::Dorian => vec![0, 6, 3, 4], // i-VII-iv-v (modal dorian vamp)
        Mode::Phrygian => vec![0, 1, 6, 0], // tension: i-bII-VII-i
        Mode::Major => vec![0, 3, 5, 4],   // I-IV-vi-V (pop classic)
    };
    let mut out = Vec::with_capacity(bars as usize);
    for i in 0..bars {
        out.push(cycle[(i as usize) % cycle.len()]);
    }
    Progression { degrees: out }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_minor_scale_has_correct_notes() {
        let s = Scale::new(Key::A, Mode::Minor);
        // A natural minor: A B C D E F G A
        assert_eq!(s.degree_to_midi(0, 0), 69); // A4
        assert_eq!(s.degree_to_midi(1, 0), 71); // B4
        assert_eq!(s.degree_to_midi(2, 0), 72); // C5
        assert_eq!(s.degree_to_midi(3, 0), 74); // D5
        assert_eq!(s.degree_to_midi(4, 0), 76); // E5
        assert_eq!(s.degree_to_midi(5, 0), 77); // F5
        assert_eq!(s.degree_to_midi(6, 0), 79); // G5
    }

    #[test]
    fn midi_to_hz_a4_is_440() {
        assert!((midi_to_hz(69) - 440.0).abs() < 1e-3);
    }

    #[test]
    fn minor_triad_is_root_third_fifth() {
        let s = Scale::new(Key::A, Mode::Minor);
        let t = s.triad(0, 0);
        assert_eq!(t, [69, 72, 76]); // A C E (minor triad)
    }

    #[test]
    fn progression_repeats_across_bars() {
        let p = chord_progression(Mode::Minor, 8);
        assert_eq!(p.degrees.len(), 8);
        assert_eq!(p.degrees[0], p.degrees[4]);
    }
}
