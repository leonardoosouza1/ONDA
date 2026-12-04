# ONDA Symphony — Design Spec

**Date:** 2026-04-24
**Author:** Leonardo + Claude
**Status:** Approved (pending implementation plan)
**Supersedes:** parts of `2026-04-23-onda-design.md` covering composition pipeline

## Motivation

The previous architecture (`harmonic.rs` + `arrange.rs` + `grammar.rs` + `drum_kit.rs`) couples synthesis, scheduling, and harmony into a flat render function. It produces sound but no music: no song form, no chord movement that drives the bass, no reactive coupling between layers beyond hard-coded sidechain. Adding melody, ambient, FX, or external input requires editing the renderer.

We pivot to a **layered, reactive symphony** with explicit musical structure. The system separates *what plays* (Sets), *who plays* (Layers), *when/where they play* (Patterns), *the song's shape* (Score), *who decides* (Maestro), and *how they communicate* (Bus). Output is the same WAV today; the same architecture supports realtime and external reactivity tomorrow without a rewrite.

## Six Primitives

### 1. Bus — shared musical state + event channel

A tick-quantized blackboard published every 16th note.

**State (read by all):**
- `bar: usize`, `beat: usize`, `step: usize` (16th-note grid)
- `chord: Chord`, `key: Key`, `scale: Scale`
- `section: SectionKind`
- `energy: f32` ∈ [0,1] — overall intensity
- `tension: f32` ∈ [0,1] — harmonic/melodic tension target
- `density: f32` ∈ [0,1] — how full the arrangement is
- `external_energy: f32` — placeholder for mic/MIDI input (0 for now)

**Events (published by Maestro & Layers):**
- `KickFired { amp }`, `SnareFired { amp }`, `HiHatFired`
- `ChordChanged { from, to }`
- `SectionChanged { from, to }`
- `PhrasePeaked { layer }`, `DropImminent { in_bars }`

**Write rules:** only Maestro writes `section/energy/key/chord`. Layers write only their own events.

### 2. Set — palette of sound producers (generalizes "drumkit")

A `Set` is a typed collection of materializers. Each Set knows how to render one stroke given context.

| Set | Members | Materializer signature |
|---|---|---|
| `DrumkitSet` | kick, snare, hihat, clap, perc samples | `hit(name, intensity) -> &[f32]` |
| `HarmonySet` | progressions, voicing rules | `chord_at(bar) -> Chord`, `voice(chord, register) -> [f32; N]` |
| `MelodySet` | scales, motif fragments, ornaments | `next_note(prev, target_tension, chord) -> Note` |
| `TimbreSet` | synth presets (bass, pad, lead) | `render(note, dur, amp, sr) -> Vec<f32>` |
| `FxSet` | risers, downlifters, impacts, sweeps | `render(kind, dur_bars, sr) -> Vec<f32>` |
| `AmbientSet` | drones, textures, foley | `render(seed, dur, sr) -> Vec<f32>` |

Sets are **pure data** + small render functions. No Bus access. No state across calls (other than precomputed buffers).

### 3. Layer — continuous voice (stateful agent)

```rust
trait Layer {
    fn id(&self) -> &'static str;
    fn tick(&mut self, bus: &Bus) -> LayerOutput;
    // LayerOutput { audio: Vec<f32>, events: Vec<Event> }
}
```

A Layer owns:
- A reference to one or more Sets
- A current `Pattern` (selected by Maestro)
- An `obedience: f32` ∈ [0,1] (pattern fidelity vs. improvisation)
- Internal state (last note, phrase position, fatigue, RNG)

Concrete layers (v1):
- `DrumLayer` — uses `DrumkitSet`, follows `KickPattern + SnarePattern + HiHatPattern`
- `BassLayer` — uses `TimbreSet.bass` + `HarmonySet`, follows `BassPattern`
- `PadLayer` — uses `TimbreSet.pad` + `HarmonySet`, follows `PadPattern`, listens for `KickFired` to sidechain
- `MelodyLayer` — uses `TimbreSet.lead` + `MelodySet` + `HarmonySet`, follows `MelodyPattern`
- `FxLayer` — uses `FxSet`, fires on `DropImminent`, `SectionChanged`
- `AmbientLayer` — uses `AmbientSet`, always-on bed under everything

### 4. Pattern — explicit "where it plays"

First-class structural templates per layer family.

```rust
KickPattern::FourOnFloor      // steps 0,4,8,12 in every bar
KickPattern::HalfTime         // steps 0,8
KickPattern::BrokenBeat       // steps 0,3,8,11

SnarePattern::Backbeat        // steps 4,12
SnarePattern::Trap            // steps 4,10,12,14

HiHatPattern::Eighth          // even steps
HiHatPattern::Sixteenth       // all steps
HiHatPattern::TrapRolls       // density-modulated

PadPattern::OnChordChange     // fire on chord boundary, sustain
PadPattern::Sustain           // hit & hold each section
PadPattern::Stab              // step 0 of each bar only

BassPattern::RootOnDownbeat   // steps 0,8 = chord root
BassPattern::Walking          // root, fifth, octave walking
BassPattern::Reese            // sustained with modulation

MelodyPattern::CallResponse   // 2 bars motif, 2 bars rest
MelodyPattern::Topline        // one note per chord, peak follows energy
MelodyPattern::Arp            // arpeggiate triad in 16ths
```

A Pattern exposes:
```rust
trait Pattern {
    fn amp_at(&self, step: usize, bus: &Bus) -> f32;     // 0 = silent
    fn note_at(&self, step: usize, bus: &Bus) -> Option<Note>;
}
```

### 5. Score — the form of the song

```rust
Score {
  bpm: f32,
  key: Key,
  sections: Vec<Section>,
}

Section {
  kind: SectionKind,                  // Intro, Verse, Build, Drop, Breakdown, Outro
  bars: usize,
  energy_curve: (f32, f32),           // start, end — Maestro interpolates
  active_layers: HashSet<LayerId>,
  pattern_overrides: HashMap<LayerId, Pattern>,  // section-specific patterns
  obedience_overrides: HashMap<LayerId, f32>,    // tighter on drops, looser on breaks
  progression: Option<Progression>,   // can change between sections
}
```

Default form (EDM template):
```
Intro 8 → Build 8 → Drop 16 → Breakdown 8 → Build 4 → Drop 16 → Outro 8
```

### 6. Maestro — the conductor

Owns the `Score`, walks it tick by tick.

Per tick:
1. Look up current section based on `bar`
2. Update `Bus.section, energy, chord, density` from section data + interpolated curves
3. On section boundary: emit `SectionChanged`, reassign `Pattern` and `obedience` to layers per section overrides
4. Anticipation: 1 bar before next section, emit `DropImminent` so `FxLayer` can prep risers
5. Optional: read emergent state from layers (e.g., melodic density) and adjust `tension`

The Maestro is the **only** writer of song-level state. Layers are autonomous within the policy it sets.

## Render loop

```
fn render(score: &Score, layers: &mut [Box<dyn Layer>], maestro: &mut Maestro, sr: u32) -> Vec<f32> {
    let total_steps = score.total_bars() * 16;
    let samples_per_step = (60.0 / (score.bpm * 4.0) * sr as f32) as usize;
    let mut out = vec![0.0; total_steps * samples_per_step + tail];
    let mut bus = Bus::new(score);

    for step in 0..total_steps {
        maestro.update(&mut bus, step);
        let mut frame_events = Vec::new();
        for layer in layers.iter_mut() {
            if !bus.is_active(layer.id()) { continue; }
            let LayerOutput { audio, events } = layer.tick(&bus);
            mix_at(&mut out, step * samples_per_step, &audio);
            frame_events.extend(events);
        }
        bus.dispatch(frame_events);  // events visible next tick
    }
    apply_global_fx(&mut out);
    out
}
```

Offline (current WAV pipeline) and realtime (audio callback) use the same loop; only the time source differs.

## Reactivity model

**Pull (state-based):** Layer reads `Bus.energy/density/chord` and decides. E.g., `HiHatPattern::TrapRolls.amp_at(step, bus) = base * bus.density`.

**Push (event-based):** Layer publishes events; other layers react next tick. Sidechain becomes a generic mechanism: `PadLayer` registers a 250ms duck on `KickFired`. Snare reverb tail boost on `DropImminent`. Melody rest on `PhrasePeaked` from another melody layer.

**External (future):** mic input writes `Bus.external_energy`; Maestro folds it into its energy curve. **Same architecture, no rewrite.**

## File layout

```
crates/onda-research/src/
  bus.rs             // Bus, Tick, Event, SectionKind, Key, Scale, Note
  maestro.rs         // Maestro, walks Score, publishes to Bus
  score.rs           // Score, Section, energy curves, default forms
  layer.rs           // trait Layer, LayerOutput, LayerId
  sets/
    mod.rs
    drumkit.rs       // refactor of current drum_kit.rs
    harmony.rs       // refactor of current harmony.rs
    timbre.rs        // refactor of current harmonic.rs (synth presets)
    melody.rs        // new: scales, motifs, note picker
    fx.rs            // new: risers, downlifters, impacts
    ambient.rs       // new: drone/texture generators
  patterns/
    mod.rs           // trait Pattern
    kick.rs snare.rs hihat.rs
    pad.rs bass.rs melody.rs
    fx.rs
  layers/
    mod.rs
    drum.rs bass.rs pad.rs melody.rs fx.rs ambient.rs
  symphony.rs        // assemble + render() driver
  main.rs            // CLI entry
```

Existing files (`drum_kit.rs`, `harmony.rs`, `harmonic.rs`, `arrange.rs`, `grammar.rs`) are refactored *into* `sets/` and `patterns/`. No code is lost; `grammar.rs` becomes the seed of the Pattern library.

## Out of scope (deferred)

- External input (mic/MIDI/audience) — `Bus.external_energy` field reserved, not wired
- Realtime audio callback — offline render only in v1
- Learned/ML patterns from data — patterns are hand-coded in v1; learning replaces or blends with them in v2
- GPU synthesis path — CPU only in v1; the `TimbreSet` interface allows GPU backends later
- Multi-track / stem export — single mono mixdown in v1

## Success criteria

A run of:
```
onda-research compose --form edm-default --bpm 128 --bars 64 --out symphony.wav
```
produces audio where:
1. Sections are audibly different (intro sparse → drop full)
2. Chord movement is audible in bass + pad (root follows progression)
3. Sidechain pumping is present in pad during drops
4. A riser appears at end of build, leading into drop
5. No layer is hard-wired in the renderer — adding a 7th layer is a `layers/foo.rs` + register call

## Implementation order (rough)

1. Bus + Score + Maestro skeleton (no audio yet, just tick loop printing state)
2. trait Layer + trait Pattern, port DrumLayer (kick+snare+hihat) using existing samples
3. Port BassLayer + PadLayer, wire HarmonySet for chord-following
4. Add MelodyLayer with one Pattern (Topline)
5. Add FxLayer (riser only) + DropImminent event
6. Add AmbientLayer
7. Section overrides for patterns/obedience, energy curve interpolation
8. Delete old `arrange.rs` once `symphony.rs` covers all current behavior

Detailed plan to be written next via writing-plans skill.
