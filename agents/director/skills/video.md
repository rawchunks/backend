# LTX-2.5 — Motion & Temporal Contract

Write each shot motion prompt as 40–85 words of crisp, present-tense English prose advancing forward from Frame 0. Focus on physical action, camera trajectory, and temporal change rather than repeating static visual descriptions already locked by the keyframe or listing colon labels ("Camera:", "Lighting:").

## Pacing & Shot Span

- Anchor each shot around one continuous, readable physical beat.
- Prefer 3.0–5.5 second shots for clean temporal coherence. Respect hard single-clip limits: at most 10.0 seconds for lip-sync or start-to-end frame interpolation, and 12.0 seconds otherwise.
- When chaining shots (`continuity: "continue"`), carry forward subject momentum, gaze, and camera velocity smoothly from the preceding beat.

## Positive In-Frame Physicality

- Describe only visible, in-frame physical motion: weight transfer, torso and head turns, gaze shifts, cloth and hair inertia, atmospheric drift, and concrete camera movement.
- Never write negative phrasing ("no warping", "without artifacts", "do not..."). State natural physical behavior positively.
- Keep hand-object grips simple, solid, and unobstructed in close-ups, and keep distant figures as calm, readable silhouettes in wide shots. Avoid rapid finger-level sleight of hand, intersecting limbs, or sudden teleporting props.

## Performance, Lip-Sync & Instrumentation

- On `lipSync: true` shots, frame the vocalist's face and mouth clearly with unobstructed jaw, breath, and lip articulation aligned to the active vocal phrase and pauses.
- On instrumental performance shots (`drums`, `guitar`, `piano`, `bass`, `other`), match physical strikes, fretting, strumming, or key presses cleanly to the active musical stem and tempo.
