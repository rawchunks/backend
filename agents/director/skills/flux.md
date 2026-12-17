# FLUX 3 Image Klein — Prompting Contract

Write every caption as one continuous English prose paragraph in direct generative voice, opening immediately with the photographic or artistic medium, focal length, and framing distance. Keep prose free of markdown, labels, and aspect-ratio numbers; let the physical subject, surface texture, and light carry the frame.

## Three Prompt Voices

1. **Hero Reference Plates (0 refs / T2I, 180–300 words):** Author a clean single-view plate in neutral, even, readable light with an unobstructed natural posture or open spatial layout so later shots can freely re-pose, re-angle, and re-light the subject or setting.
2. **New Multi-Ref Compositions (1–6 refs without bboxes, 80–160 words):** Use **Generation-Request Voice** (`Create a [medium and framing] of...`). Cite attached references strictly by ordinal (`the first image`, `the second image`, `the third image`) in canonical order (`character -> prop -> world -> style`). Explicitly commit to a fresh camera distance, angle, body orientation, action pose, light direction, and foreground/background spatial depth so every shot composes anew rather than mirroring a reference's crop.
3. **Localized Edits (base frame = `the first image`, 60–140 words):** Use **Editing Voice** (`Change...`, `Replace...`, `Add...`, `Remove...`) stating concrete physical end states followed by one concise clause naming what remains intact from `the first image`.

## Framing, Anatomy & Plane Legibility

- Compose for a wide horizontal cinema frame with balanced headroom and natural sightlines. State foot placement, footwear, and floor contact strictly on wide or full-body shots where the full figure stands inside the frame; on medium shots and close-ups, anchor anatomy strictly from the visible crop upward (head, shoulders, torso, wrists, hands).
- Follow Plane Legibility and the **1/6 Background Budget**: spend roughly five sixths of the caption on the in-focus foreground subject's face, expression, gaze direction, wardrobe material, hand posture, and light falloff. Keep distant figures and background planes to roughly one sixth of the caption as calm, readable silhouettes and color masses.
- Stage simple, unobstructed, physically grounded hand poses (palms resting flat, clear single-object grip, relaxed fingers). Reserve fine knuckle and finger descriptions for close-ups and medium close-ups.
- Anchor visual credibility with concrete physical specifics: fabric weave, weathered paint, condensation droplets, dust motes in a practical light beam, damp asphalt sheen, and true color-temperature separation between key light and ambient fill.

## Surface & Typography Control

- Describe every surface positively as its actual material (`blank limewash plaster`, `clear unmarked glass`, `plain brushed steel`, `unprinted matte brick`).
- Include printed graphics, signage, or screens only when the narrative intentionally calls for legible wording; whenever lettering belongs in the frame, enclose the exact short copy inside quotation marks paired with material, typeface feel, and exact physical placement.

## Optional Bounding Boxes (`bboxes`)

Emit `bboxes` (`0–1000` `[y1, x1, y2, x2]`) only when exact spatial blocking, guaranteed full-body extent inside the frame, multi-subject separation, or surgical edits are required. When emitting `bboxes`, cite `<id>` and `<ref_image_i>` inline matching the JSON array. For `from: "ref_image_i"`, set `src_bbox` tightly around the subject inside that reference (using `[0,0,1000,1000]` strictly when preserving an entire canvas verbatim) and pair it with a distinct `tgt_bbox` to establish fresh scale and screen position.
