# 잠깐 시간 될까 — 음악중심 2023-05-13 (이무진) LED 분석

Source: https://youtu.be/UDOSQelY_YY. The video is 1080p, 29.97 fps, 228.6 s long, and has 6851 frames. Every frame was checked.

**Time offset:** broadcast time = original track time − 4.18 s. This was measured by cross-correlating the onset envelopes, and the value was the same across the whole song.

## Files
| File | Contents |
|---|---|
| `timeline_strip.jpg` | One frame every 2 s. The bar colour shows the LED scene, and the label gives the scene and the song section. |
| `scene_S1..S5.jpg` | Three LED crops per scene (static, not deskewed), plus a palette chip row (k-means with 7 colours; hex, luma Y and share). |
| `palette.json` | The same palette values. |
| `frames.csv` | One row per frame: t (broadcast and original), shot, camera type, estimated LED fraction, LED scene and song section. |
| `sections/` | The best wide 1080p frame for each song section, plus `sections.json` (section, start/end, LED scene, one-line Korean description, and other sections that use the same scene). |

## Camera
- 36 hard cuts, so 37 shots. Average shot length is 6.2 s.
- Many shots have a slow crane, zoom or dolly move (zoom-outs at 36.8–44.8, 127–136 and 214–223 s).
- Shot types: 16 wide, 9 medium (2 of them low angle), 12 close.
- Wide shots show 50–65 % LED. Close-ups have the LED as a soft, moiré-textured backdrop behind the singer.

## LED scenes (5)
| ID | Content |
|---|---|
| S1 | Street panorama seen from far away. A row of blue-roofed houses; a small "Ordinary Confession" shop on the left; a green tree, white clouds and a sky-blue sky. |
| S2 | Street with lamps and gabled houses. Two yellow-lit lamps, half-timbered houses with blue roofs, and a big green tree. |
| S3 | Street with wisteria and a blue bicycle. A purple wisteria (lupine-like) on the left, a round tower building in the centre, and a light-blue bicycle with a wicker basket on the right. |
| S4 | The shop front, close. A pale-blue "Ordinary Confession" sign, glass windows with "Ordinary Confession LEE MU JIN" hand-lettered on them, and a pink bag sign. |
| S5 | Bridge only. One big blue flower in close-up: thick navy outline over a blue watercolour wash. |

Proof that these are separate LED images and not just different camera angles: in identical front-wide shots (0:07, 0:40, 1:03, 2:08) the picture behind the singer is different each time.

## Style (all scenes)
- Black fine-liner line art (an ink pen look with uneven line weight) over a light watercolour wash.
- The base is a warm cream-pink paper colour, #DAD5DC to #E0D8E1, luma about 215. About 40–50 % of the area is left nearly white.
- Colour appears only in small accents: the sky-blue sky (#AFCCE0), blue roofs and window frames (#254567, #4A83A4), the yellow of the lamps, the green of the trees, and the purple of the wisteria.
- The line colour is dark navy-black (#12233F to #22323C, luma about 45), and lines make up roughly 15 % of the image.
- The overall tone is low-saturation pastel. Only the singer's royal-blue jacket stands out against it, and the blue of the background is tuned to match it.
- Composition:
  - It is a frontal street-elevation view. The eye level is at the bottom of the screen, so the ground is hidden behind the stage and band.
  - The buildings are drawn very large: the 3–4 storey façades fill the whole LED height, and one window is about the singer's height.
  - Perspective is weak, with only a slight vanishing point.
  - The sky is limited to the top 15–25 %.
  - The centre of the screen behind the singer holds the key motif: the shop, the bicycle or the tree.

## Motion
- Inside each scene the image is **static**: no animation, no clouds drifting, no lamps flickering.
- Measured against the truss bulbs, the LED image moves 0–5 px/s across a 1920 frame. That is measurement noise, under 0.3 % of the width per second.
- Everything that looks like movement on screen comes from the camera: the crane, zoom and parallax.
- Scene changes are dissolves of about 0.4–0.8 s. The ones that show on screen:
  - S4→S5 at 174.4–174.9 s;
  - S5→S4 at 182.4–183.2 s;
  - S2→S3 at 217.4–218.0 s.
- The other changes are hidden behind camera cuts. Their boundaries in `frames.csv` are within about ±1 s.
- During close-up runs (87–110 s and 149–154 s) only a small part of the picture is visible, so the scene label there is an estimate.
- No zoom or Ken Burns move was detected.
- **Confetti** (3:05–3:48) is real paper. It falls in front of the singer's face and the band, and it is not on the LED.

## LED scene by song section (broadcast time)
| Section | Time | LED |
|---|---|---|
| intro | 0:00–0:20 | S1 → S2 |
| verse1 | 0:20–0:38 | S2 (low angle) → S3 from 0:28 |
| pre1 | 0:38–1:01 | S3 → S2 (about 0:56) |
| chorus1 | 1:01–1:19 | S2 → S4 (1:12.6) |
| verse2 | 1:19–1:50 | S1 (mostly close-ups of the band) |
| pre2 | 1:50–2:09 | S4 |
| chorus2 | 2:09–2:46 | S4 → S1 → S2 (2:39) |
| bridge | 2:46–3:00 | S4 → **S5 blue flower** (2:54.5) |
| last chorus | 3:00–3:36 | S5 → S4/S1/S2 alternating by cut, plus real confetti |
| outro | 3:36–3:49 | S2 → S3 dissolve (3:37.6), ending wide |

Summary:
- The picture changes about once per section, and only by soft dissolves.
- The emotional peak, the bridge, is the only place it switches to a different motif, the big flower.
- The chorus parts mostly show the shop front (S4) with the title lettering.
