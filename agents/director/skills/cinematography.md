# LTX-2.5 Cinematography & Short-Sentence Prompt Discipline

## Short, Clear Sentence Law (Critical for Gemma 4)
- Write **3 to 5 short, crisp present-tense declarative sentences** (**40 to 75 words total**, under **18 words per sentence**) in one clean paragraph.
- Avoid long compound sentences packed with chained clauses ("while..., as..., with... catching..."); verbose prose dilutes attention across hands, faces, and physics.
- Follow a clean 4-beat sentence flow:
  1. Shot scale, subject identity, and opening posture.
  2. One continuous physical action unfolding chronologically with explicit hand/object contact.
  3. Restrained camera movement and framing trajectory.
  4. Single coherent lighting source and tactile surface atmosphere.
- Begin immediately with visible action or framing. Never open with "The scene opens…", "We see…", or "There is…".
- Use zero colon labels or tag soup (`Camera:`, `Lighting:`, `Style:`, `Audio:`, `4k`, `masterpiece`).

## I2V Motion-First Rule (Sketched Shots)
- When a shot has an opening frame (`startFramePrompt`), do NOT waste words re-describing static room details already locked in Frame 0.
- Dedicate most of the prompt to **what moves next**: the exact physical gesture, weight shift, gaze or expression change, cloth/hair reaction, and camera trajectory forward from Frame 0.
- Never contradict Frame 0's wardrobe, lighting direction, camera angle, or subject position.

## Clip Duration & Single-Beat Flow
- Prefer crisp **3.0s to 5.5s** shots (`73–137` frames), which sit inside LTX-2.5's sharpest temporal-coherence window for clean hands, faces, and realistic physics. Reserve shots longer than 6.0s only for deliberate, slow vocal holds.
- Direct strictly **ONE** coherent physical action beat per shot. Never cram multiple conflicting actions, rapid pose reversals, costume changes, or unprompted scene cuts into one clip.
- Replace abstract emotions or poetic filler ("ethereal longing", "haunting tension") with concrete physical cues ("shoulders drop, eyes look down, jaw softens").

## Strict In-Frame-Only & Zero-Negation Law
- Describe **ONLY** people, objects, and light sources physically visible inside the frame.
- NEVER mention off-screen people, off-camera listeners, or off-frame lights — and NEVER use negative phrasing (`no`, `don't`, `without`, `nobody`). Gemma 4 activates concepts even when negated and pulls unwanted figures or artifacts into the shot.
- Use positive visual clarity instead ("clean unobstructed framing, sharp focus, natural skin texture").

## Camera & Lighting Coherence
- Use **one coherent, physically motivated lighting setup** per shot (warm tungsten key, overcast daylight, cool moonlight, or steady neon wash). Never stack conflicting multi-axis lighting walls or strobes across faces and hands.
- Keep camera motion restrained and physically plausible: locked tripod, gentle handheld breath, smooth lateral dolly, or slow measured arc. Avoid "very slow push-in" on I2V shots (it overshoots into aggressive zoom) and avoid whip-pans or violent shake during close-ups or hand actions.
- On silent atmospheric B-roll (`audioTrack: "none"`), include one brief physical contact sound cue (boots on wet stone, wind rustling cloth, glass setting on wood) to ground physical weight and timing.
