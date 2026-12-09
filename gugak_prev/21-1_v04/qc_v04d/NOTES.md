21-1 v04d (internal QC, not for 재현)
- The old displacement warp on the sea is gone: 82 rigid painted pieces (SAM 2.1 + a second SAM pass inside pieces > 60k px, crop-edge masks rejected), each piece only bobs down / tilts on the 140 BPM beat.
- Foam = S<25 & V>140 and union width <= 700 (same fix as 21-2: pale far rows no longer chain to near crests).
- Wide bands (> 600 px) only bob, no tilt (a tilt would lift one end).
- Dark crack between far shells (f2600, x705-760 y588-602): the hidden continuation had copied a sky notch from the piece's own top outline.
  Continuation pixels > 30 levels darker than LaMa's fill now use LaMa. Scan of frames 300/900/1500/2100/2600/3300/4500 for render-darker-than-painting spots: only real painted shell interiors revealed, no cracks.
- Mac loopqc: in-loop ratio 1.03, step max 1.05.
