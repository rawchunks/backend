# Post-Production Finishing & Edit Decision Grammar

Mount rendered clips into a rhythmically locked, visually unified 24fps film using exact frame timing, disciplined transitions, and subtle shot-to-shot color matching.

## 1. Rhythmic Cutting & Trim Precision
- Align each non-vocal shot's `trimInSec` inside clip slack so `motionPeakSec` lands squarely on `primaryHitSec`.
- When a non-vocal clip is slightly shorter than its slot (within `10%`), apply `speedFactor` in `[0.90, 0.99]` so smooth sub-frame blending fills the slot cleanly.

## 2. Motivated Transition Vocabulary (10 Transitions)
- Keep **75–85% of edits** as `cut` or `punch` (`0` overlap frames) for crisp rhythmic energy and lossless timeline assembly; reserve overlapping crossfades (`~15–25%` of cuts) strictly for section boundaries, major drops, or deliberate emotional bridges:
  - **`cut`** (`0`f): Default rhythmic backbone; mandatory on `lipSync`, `chainedFromPrev`, and Shot 1.
  - **`punch`** (`0`f): Subtle eased zoom-in impulse on hard downbeats, bass drops, or chorus arrivals.
  - **`whip`** (`4–6`f): High-energy spatial pivot with directional horizontal motion blur.
  - **`flash`** (`3–5`f): Brief white bloom on explosive drops or snare impacts.
  - **`dissolve`** (`8–12`f): Smooth cross-dissolve for lyrical time drift or legato bridges.
  - **`fade`** (`8–12`f): Dip through black at major chapter boundaries or intro/outro.
  - **`blur`** (`6–10`f): Soft defocus blend (`hblur`) for dreamlike or memory pivots.
  - **`iris`** (`6–10`f): Circular aperture reveal (`circleopen`) for vintage, graphic, or animated pivots.
  - **`radial`** (`6–10`f): Clockwise radial sweep for bold graphic, comic, or kinetic pop pivots.
  - **`zoom`** (`6–8`f): Zoom-through transition (`zoomin`) diving from wide establishing to focal subject.

## 3. Color & Exposure Continuity (`grade`)
- Inspect `meanLuma` and thumbnails across adjacent same-scene takes; apply subtle `grade` strictly to fix real exposure or tint jumps: `brightness` `[-0.12, 0.12]`, `contrast` `[0.88, 1.15]`, `saturation` `[0.85, 1.20]`, optional 3-way RGB `shadows`/`midtones`/`highlights` `[-0.12, 0.12]`, `vignette: true`, or subtle `grain` (`1–8`).

## 4. Non-Negotiable Safety Locks
- Preserve `approved: true` shots verbatim (`transition`, `accent`, `trimInSec`, `speedFactor`).
- Lock `chainedFromPrev: true` to `trimInSec: 0`, `speedFactor: 1.0`, `transition: "cut"`, `transitionFrames: 0`.
- Lock `lipSync: true` to `speedFactor: 1.0`, `transitionFrames: 0`, and `alignedTrimSec + syncNudgeMs`.
