# B2 (21-1) preview

- Rendered on the MacBook (5400 frames, 60 fps, 2640x960 → 1980x720). Pushed copy re-encoded at crf 21 (80 MB) from the Mac crf 18 preview.
- qc (660x240): wrap 2.02, step mean 0.53. The "dark-hole" count hits every frame: a dark navy wave band near x≈1010–1040, y≈680–700 (full res), not a hole.
- Loop-point check: frames 5396–3 re-rendered on the PC at full res. 5399→0 mean diff 1.607 = 0→1 1.607 (qc scale 0.68 vs 0.67), so the render loops cleanly.
- The wrap jump in the preview is H.264 GOP pumping: every keyframe (every 250 frames) steps 2.45× the neighbouring steps, and frame 0 is a keyframe while 5399 ends a GOP. Final ProRes/HAP masters will not have it.
