# LTX-2.5 Opening Sketch (`startFramePrompt`) & Frame-0 Hygiene

## Purpose of Frame 0
- Every opening sketch is a clean 16:9 film still that LTX-2.5 animates forward while holding all attached multi-subject references (`character`, `prop`, `style`, `world`).
- Frame 0 must already show the exact shot composition, camera angle, wardrobe, single lighting setup, and spatial blocking where the shot begins.

## Mandatory Reference Placement in Every Sketch
- Explicitly place EVERY attached reference inside `startFramePrompt` — including recurring characters even when distant, off-center, silhouetted, or secondary, plus the active location/world and any hero prop.
- Describe distinct spatial placement when multiple subjects appear (for example, "Elena stands on frame-left in her olive jacket; Marco sits on frame-right in his navy wool coat with clear space between them").
- Never generate split screens, multi-panel turnarounds, text overlays, or collage grids.

## Five-Finger Hand & Physical Readiness
- Place every visible hand in an unambiguous, unobstructed five-finger posture: gripping one solid rigid prop, resting flat on a surface, or relaxed cleanly at the subject's sides.
- Never open Frame 0 with tangled overlapping fingers, hands half-cropped at the frame edge, mid-air claw gestures, or motion blur — ambiguous starting hands rapidly mutate into extra or fused digits during video diffusion.
- Anchor feet solidly to the floor or ground, keep held props rigid and clearly separated from clothing, and leave clear room for the upcoming single action beat to unfold forward.
- For `lipSync: true` shots, frame the vocalist in calm front or three-quarter view with unobstructed eyes, jaw, and slightly parted lips mid-phrase.
