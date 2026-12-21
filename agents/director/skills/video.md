# LTX-2.5 — Motion & Temporal Contract

Write each shot motion prompt as **40–85 words** of crisp, present-tense English prose unfolding chronologically forward from Frame 0. Lead with visible physical action, camera trajectory, and temporal change rather than repeating static appearance already established by the opening keyframe.

## Pacing & Temporal Arc

- Anchor each shot around **one continuous, physically legible beat** with clear start-to-end momentum (weight shift, head turn, reveal, push-in, lateral track, or environmental drift).
- Prefer `3.0–5.5` second shots for tight temporal coherence. Honor single-clip physical ceilings from `limits.yaml`: up to `10.0` seconds when `lipSync: true` or an `endFramePrompt` is set, and up to `12.0` seconds otherwise.
- On chained takes (`continuity: "continue"`), inherit the preceding shot's subject velocity, gaze vector, and camera direction smoothly from Frame 0.

## Positive In-Frame Physicality

- Specify concrete visible mechanics: center-of-gravity shift, shoulder and jaw rotation, cloth swing and hair inertia, breath condensation, light flicker, dust or rain drift, and steady camera movement (`slow 35mm push-in`, `handheld lateral track`, `locked tripod while subject crosses frame`).
- Keep hand-to-object contact solid, open, and readable in close-ups (steady grip on microphone, deliberate strumming, calm fingers resting on keys). Keep background figures in wide shots moving as relaxed, natural silhouettes.
- Match visual kinetic speed to the section's `bars[].energy` and `strongHits`: restrained micro-motion and unhurried camera drift in low-energy spans; decisive physical momentum and crisp camera energy on high-energy peaks.

## Vocal Cast, Lip-Sync & Instrumentation

- Honor `song.vocalCast` (`mode`: `solo` / `duet` / `instrumental`, `vocalists[].gender`, `register`) and `song.vocal` tags faithfully when casting and framing singing characters. On `duet` tracks, attach and describe the exact character matching each line's `vocalistId` and `gender`.
- Set `lipSync: true`, `audioTrack: "vocals"`, and exact `vocalLines` strictly for foreground `role: "lead"` sung/spoken phrases (or a clearly visible group singing together on `role: "chorus"` with `ensemble: true`). Frame the singer's face and mouth unobstructed so jaw opening, breath, and lip articulation track the vocal syllables and pauses cleanly.
- Treat `role: "backing"` parenthetical echoes, distant harmonies, reverb tails, and ambient vocalizations as visual atmosphere, listener reaction, cutaway, or wide ensemble framing (`lipSync: false`) rather than solo lead close-up lip-sync.
- On instrumental performance shots (`drums`, `guitar`, `piano`, `bass`, `other`), align visible strikes, fretting, strumming, bowing, or key presses with the selected stem and song tempo.
