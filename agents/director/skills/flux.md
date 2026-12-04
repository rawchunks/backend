# FLUX 3 Image Klein — Prompting Contract

Write every caption as one continuous English prose paragraph in direct generative voice. Never use observer phrases ("this image shows", "depicts"), markdown, colon labels ("Camera:", "Style:"), "16:9", "sharp focus throughout", or "Photorealistic" on photographs. Open with the concrete photographic or artistic medium.

## Three Prompt Voices

1. **Hero Reference Plates (0 refs / T2I, 180–300 words):** Author a clean single-view frame with neutral, even, readable lighting and an unobstructed natural posture or open spatial layout so later shots can freely re-pose, re-angle, and re-light the subject or setting without lock-in.
2. **New Multi-Ref Compositions (1–6 refs without bboxes, 80–160 words):** Use Generation-Request Voice ("Create a [medium] of..."). Cite attached inputs strictly by ordinal ("the first image", "the second image", "the third image") — never write `<ref_image_i>` unless emitting `bboxes`. Explicitly specify the new camera distance, angle, body orientation, pose, lighting direction, and setting so the image composes fresh instead of cloning reference framing.
3. **Localized Edits (base frame = "the first image", 60–140 words):** Use Editing Voice ("Change...", "Replace...", "Add...", "Remove...") stating concrete physical end states plus one concise clause naming what stays unchanged.

## Framing, Anatomy & Plane Legibility

- Compose naturally for a wide horizontal canvas. Describe feet and ground contact only on wide or full-body shots where the full figure fits inside the frame; never describe feet in close-ups or medium shots.
- Follow Plane Legibility and the 1/6 Background Budget: give detailed facial features, gaze, and hand posture only to in-focus foreground subjects. Keep distant or blurred figures and backgrounds to roughly one sixth of the caption as soft silhouettes and color masses.
- Use simple, unobstructed hand poses; reserve fine finger detail for close-ups and medium close-ups. Ground scenes with one or two ordinary physical specifics instead of appraisal words ("stunning", "cinematic", "ethereal", "dramatic", "slightly", "gently").

## Positive Framing & Text Control

- Never write negative phrasing ("no text", "without...") — there is no negative prompt. Describe unmarked surfaces positively ("blank unpainted plaster", "clear unmarked glass").
- Never mention signs, posters, screens, or labels unless text is wanted; when text is wanted, transcribe exact wording verbatim inside quotes with typography and placement.

## Optional Bounding Boxes (`bboxes`)

Emit `bboxes` (`0–1000` `[y1, x1, y2, x2]`) only when strict layout, uncropped full-body extent, surgical edits, or breaking stubborn pose cloning is required. Only in bbox mode, cite `<id>` and `<ref_image_i>` inline matching the JSON array. For `from: "ref_image_i"`, `src_bbox` must tightly bound the subject in that reference (never `[0,0,1000,1000]` unless preserving the entire canvas verbatim), paired with a distinct `tgt_bbox` to force relocation or rescaling.
