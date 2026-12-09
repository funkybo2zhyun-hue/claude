# HAP Q colour check, 국악 finals (12/9)

Question: do the 국악 HAP Q finals have the blue / washed-out look 재현 saw on the O Holy Night HAP files?
Answer: no. The HAP decode matches the RGB master within compression noise: no blue cast, no lifted blacks.

## Encode chain
- Master: our own renderer writes 8-bit BGR straight into ffmpeg (rawvideo bgr24 → ffv1 lossless, RGB).
- HAP: `ffmpeg -f concat -i list.txt -r 60 -c:v hap -format hap_q -chunks 4`; the encoder takes the RGB frames directly (rgb0). There is no YUV step anywhere, so no limited/full-range or 601/709 matrix is involved.
- MOV stream: codec hap, tag HapY (= HAP Q), pix_fmt rgb0, colour tags all "unknown". HAP has no YUV range or matrix; a player decodes the YCoCg-DXT5 texture straight to RGB.

## Method
- Frames 0 / middle / last of each HAP file decoded with ffmpeg's HAP decoder to rgb24 PNG, with no scaling.
- Master frames for the same indices rendered again with the same scripts. The 07-1 lossless parts were deleted after the earlier verification; the renderer is deterministic.

## Numbers (mean RGB, whole frame)

| file | frame | master R/G/B | HAP R/G/B | mean diff R/G/B | mean abs diff |
|---|---|---|---|---|---|
| 21-2 | 0 | 71.81 / 92.84 / 119.70 | 71.45 / 91.60 / 119.01 | -0.35 / -1.24 / -0.69 | 2.52 |
| 21-2 | 1668 | 68.14 / 89.68 / 116.45 | 67.75 / 88.43 / 115.76 | -0.39 / -1.24 / -0.69 | 2.43 |
| 21-2 | 3335 | 71.80 / 92.80 / 119.65 | 71.48 / 91.55 / 118.95 | -0.32 / -1.25 / -0.69 | 2.56 |
| 07-1 | 0 | 74.87 / 74.14 / 52.65 | 75.19 / 74.75 / 52.31 | +0.32 / +0.61 / -0.34 | 1.72 |
| 07-1 | 2700 | 74.98 / 74.23 / 52.71 | 75.30 / 74.85 / 52.36 | +0.32 / +0.61 / -0.35 | 1.71 |
| 07-1 | 5399 | 74.87 / 74.14 / 52.65 | 75.19 / 74.76 / 52.31 | +0.32 / +0.61 / -0.34 | 1.71 |

Levels (R/G/B):
- 21-2: master p1 1/22/39, p99 233/234/244; HAP p1 0/20/37, p99 234/235/248.
- 07-1: master p1 14/26/19, p99 223/178/145; HAP p1 14/26/17, p99 225/178/147.
- Blacks are not lifted (HAP p1 equal to or below the master's) and whites are not crushed.

Patches (40x40 mean, hue°/sat/val, master → HAP): see `patches.json`.
- 21-2 sky: 209/215/77 → 209/215/76
- 21-2 moon: 15/21/197 → 12/20/196
- 21-2 dark sea: 212/114/134 → 213/114/134
- 21-2 cloud: 217/81/169 → 217/80/168
- 07-1 dark water: 85/88/61 → 84/90/62
- 07-1 mid: 18/110/202 → 18/111/203
- 07-1 highlight: 29/75/224 → 29/75/224

Side by side at 100 % (left master | right HAP): `side_*_crops.png`; whole frames (top master / bottom HAP): `side_*_full.jpg`.

## Notes
- The 21-2 v01 final reaches 255 on some pixels (no soft knee in v01). 21-2 v02 caps at 232.
- 07-1: single HAP pixels reach 254 where the master is 235. These are DXT block overshoots on isolated bright pixels, not a level shift.
- If these files still look blue or washed out in the show player, the cause is on the playback side (how the player handles HapY), not in the files.
