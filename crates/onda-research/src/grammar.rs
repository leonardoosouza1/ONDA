//! Canonical rhythm grammar for electronic music.
//!
//! These patterns encode established musical practice as a PRIOR over the
//! swarm's learned bar templates. Because 36 diverse tracks average to near-flat
//! distributions, we blend the learned pattern with the canonical one:
//!
//!   blended[pos] = alpha × canonical[pos] + (1-alpha) × learned[pos]
//!
//! alpha=0.7 gives the model musical structure while preserving some learned variation.
//!
//! Pattern semantics: probability of firing at each 16th-note position (0..16).
//! 1.0 = always fire; 0.0 = never fire.

use crate::instrument::InstrumentClass;

/// 4-on-the-floor kick: beats 1,2,3,4 = 16th positions 0,4,8,12.
/// Light anticipation notes at 3,11 (the "e of 4" and "e of 3").
const KICK_4ONFLOOR: [f32; 16] = [
    1.0, 0.0, 0.0, 0.1,   // beat 1 + faint anticipation
    1.0, 0.0, 0.0, 0.0,   // beat 2
    1.0, 0.0, 0.0, 0.1,   // beat 3 + faint anticipation
    1.0, 0.0, 0.0, 0.0,   // beat 4
];

/// Snare on beats 2 and 4 (backbeat): 16th positions 4 and 12.
const SNARE_BACKBEAT: [f32; 16] = [
    0.0, 0.0, 0.0, 0.0,   // beat 1: silent
    1.0, 0.0, 0.0, 0.0,   // beat 2: snare
    0.0, 0.0, 0.0, 0.0,   // beat 3: silent
    1.0, 0.0, 0.0, 0.0,   // beat 4: snare
];

/// 8th-note hihat: every other 16th (positions 0,2,4,6,8,10,12,14).
/// Slightly accented on beats (0,4,8,12) for groove feel.
const HIHAT_8TH: [f32; 16] = [
    0.9, 0.0, 0.7, 0.0,
    0.9, 0.0, 0.7, 0.0,
    0.9, 0.0, 0.7, 0.0,
    0.9, 0.0, 0.7, 0.0,
];

/// Bass locked to kick: fires on beats + syncopated passing notes.
/// Kick positions (0,4,8,12) are loud; "and-of-beat" (2,6,10,14) soft.
const BASS_GROOVE: [f32; 16] = [
    1.0, 0.0, 0.4, 0.0,   // beat 1 strong + soft passing note
    0.8, 0.0, 0.4, 0.0,   // beat 2 slightly softer
    1.0, 0.0, 0.4, 0.0,   // beat 3
    0.8, 0.0, 0.4, 0.0,   // beat 4
];

/// Pad: chord change on bar downbeat + optional half-bar change.
/// Pads sustain — they only "fire" (retrigger) when the chord changes.
const PAD_DOWNBEAT: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0,   // bar start: chord trigger
    0.0, 0.0, 0.0, 0.0,
    0.6, 0.0, 0.0, 0.0,   // half-bar: optional chord variation
    0.0, 0.0, 0.0, 0.0,
];

/// Lead: off-beat syncopation. Fires on the "ands" and "e"s, avoids downbeats.
/// This creates forward motion / tension against the kick-snare backbone.
const LEAD_SYNCO: [f32; 16] = [
    0.2, 0.7, 0.0, 0.0,   // pickup into beat 1
    0.0, 0.0, 0.8, 0.0,   // and-of-2
    0.2, 0.7, 0.0, 0.0,   // pickup into beat 3
    0.0, 0.0, 0.8, 0.0,   // and-of-4
];

/// Return the canonical 16th-note probability pattern for a given class.
pub fn canonical_pattern(cls: InstrumentClass) -> [f32; 16] {
    match cls {
        InstrumentClass::Kick  => KICK_4ONFLOOR,
        InstrumentClass::Snare => SNARE_BACKBEAT,
        InstrumentClass::Hihat => HIHAT_8TH,
        InstrumentClass::Bass  => BASS_GROOVE,
        InstrumentClass::Pad   => PAD_DOWNBEAT,
        InstrumentClass::Lead  => LEAD_SYNCO,
    }
}

/// Blend a learned bar pattern with the canonical one.
///
/// `alpha` = weight on the canonical pattern (0.0 = pure learned, 1.0 = pure canonical).
/// Recommended: 0.6–0.75 for musical structure while keeping learned character.
pub fn blend_with_grammar(learned: &[f32; 16], cls: InstrumentClass, alpha: f32) -> [f32; 16] {
    let canon = canonical_pattern(cls);
    let mut out = [0.0f32; 16];
    for i in 0..16 {
        out[i] = (alpha * canon[i] + (1.0 - alpha) * learned[i]).clamp(0.0, 1.0);
    }
    out
}
