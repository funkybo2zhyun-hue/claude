# R6f (홍매 R6 v02) preview — rendered on the PC

- 3600 frames, 60 fps, 2640x960 rendered → preview 1980x720 H.264 (crf 16, intra-refresh, 62 MB).
- Part 2 died at frame 1610 (out of memory while another job held 42 GB); frames 1610–1799 were re-rendered and spliced (same code, deterministic).
- vis: lag1s mean 3.9 >8:11% >20:6% | lag3s mean 5.8 >8:15% >20:8%
- qc: wrap 0.75, step mean 0.17, max 0.25. "dark-hole" hits (768 frames, ~9 px at 660x240) sit around x≈129–133 → petals crossing, not holes.

## Loop point (loopqc: |last→first| / mean of the 4 neighbouring steps, target ≤ 1.2)

| file | loop_local | keyframe jump | size |
|---|---|---|---|
| lossless reference (ffv1) | **1.00** | – | – |
| **HAP Q 2640x960 (delivery format)** | **1.00** | 1.00 (all intra) | 7.3 GB |
| this preview: x264 crf16 intra-refresh | 5.98 | none | 62 MB |
| x264 crf10 intra-refresh | 3.77 | none | 141 MB |
| x264 crf14 tune grain intra-refresh | 3.72 | none | 108 MB |
| x264 all-intra crf12 | 0.93 | 1.04, but 5× temporal grain shimmer | 526 MB |
| old x264 crf18 keyint 250 | – | 4.4× at every keyframe | – |

R6f moves very slowly (mean step 0.14 grey levels at 660x240), so any lossy inter-frame H.264 shows its quality reset at frame 0 as a jump.
The render and the HAP Q delivery file loop seamlessly. The H.264 preview has a visible grain reset at the loop point. It is a preview artifact only.
