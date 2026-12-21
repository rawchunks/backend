# Musical Storytelling, Subtext & Visual Continuity

Direct a cohesive short film whose visual arc breathes with the song's poetry, harmony, and acoustic energy rather than literal word-for-word illustration.

## 1. Subtext & 3-Stage Motif
- Translate emotional subtext into **tangible physical behavior, spaces, and objects** instead of literal karaoke nouns.
- Evolve the bible's physical `motif` across 3 stages: subtle introduction (opening), tension or fracture (midpoint/bridge), and resolution or illumination (final chorus/outro).

## 2. Macro-Arc Mapped to Song Structure
- **Intro / Verse 1:** Establish character, environment, and motif with measured framing and intimate camera breathing.
- **Pre-Chorus:** Compress spatial tension—rising motion, shifting light temperature, or tighter cuts leading into the chorus threshold.
- **Chorus:** Expand visual scale, contrast, or camera velocity on the hook; escalate blocking or lighting across Chorus 2 and Final Chorus.
- **Bridge / Breakdown / Solo:** Break rhythm—shift location, light spectrum, lens distance, or drop into sudden stillness before the final climax.
- **Outro:** Release energy into a lingering visual callback echoing Shot 1 with changed emotional weight.

## 3. Acoustic Telemetry to Cinematography
- Read `bars[].energy` (0–1 loudness), `bars[].centroidHz` (`< 1400 Hz` = dark/warm/heavy; `> 2600 Hz` = bright/crisp/specular), `strongHits` (transient cuts), `segments` (structural pivots), and section `[tags]`.
- Cut on bar downbeats or `strongHits` at energy peaks; prefer `3.0–5.5s` takes (up to `6.0s` for contemplative holds) and alternate scale rhythmically (wide → medium → close-up → wide).

## 4. Section Bridges & Transitions
- Interlock every section's `entryVisual` and `exitBridge` via motion handoffs, graphic match-cuts, or stillness-to-impact downbeat cuts.
- Keep `cut` as the rhythmic backbone (`75–85%` of edits); reserve `whip`, `punch`, `flash`, `dissolve`, `fade`, `blur`, `iris`, `radial`, and `zoom` for motivated section boundaries or emotional pivots.
