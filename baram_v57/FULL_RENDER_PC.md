# 바람의 노래 ⑤ feathers v4 — full render (2640x960, 60 fps, 1694 frames, alpha)

Approved look = preview v4 (feathers_v4_settings.txt). Same motion/light; only W/H/FPS/SPP change.
Verified in cloud: full-res frame 1200 @60 matches preview frame 600 @30 (alpha IoU 0.97).

PC (one GPU job at a time — only when the GPU is free), PowerShell in this folder:

```
$env:MOTION="3"; $env:HERO="1"; $env:FADE=".45"; $env:NH="8"; $env:HZ0="4.5"; $env:HZ1="6.0"; $env:HEZ="5.0"
$env:FOCUS="6"; $env:FSTOP="2.8"; $env:MODE="B"; $env:SHE="1000"; $env:BASE=".36"; $env:ROUGH=".3"; $env:SPEC="1.0"
$env:KEY=".15"; $env:COAT=".4"; $env:TRANS=".55"; $env:MOON="7"; $env:MA="5"; $env:RIM="3.5"; $env:DOORL="230000"
$env:N="11"; $env:Z0="5"; $env:ZR="7"; $env:VIEW="AgX"; $env:W="2640"; $env:H="960"; $env:FPS="60"; $env:SPP="48"
blender -b --python-exit-code 1 -P fb3.py -- out_feathers all
```
(fb3.py sets Cycles CPU; for GPU add after factory reset: prefs compute_device_type=OPTIX + sc.cycles.device='GPU'.)
Frames out_feathers/f_0000..f_1693.png (RGBA straight alpha) → HAP alpha:
`ffmpeg -framerate 60 -i out_feathers/f_%04d.png -c:v hap -format hap_alpha -chunks 8 바람의노래_5_깃털_알파_2640x960_60p.mov`
Final → F:\연말\바람의노래\ (only after 재현 OKs in his own words).
