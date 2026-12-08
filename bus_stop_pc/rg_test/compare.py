"""stack v22 (top) and the test (bottom) -> H.264 mp4 + representative jpg + QC sheets (thumbnail 440x160, 100% crops)"""
import subprocess, numpy as np, cv2, os, sys
D = r"E:\밤무대_버스정류장_PC\rg_test"
SP = r"C:\Users\JAEHYUN\AppData\Local\Temp\claude\s\862648407594\scratchpad\rg"
A, B = os.path.join(D, "v22_H5_f525.mkv"), os.path.join(D, "H5rg_f525.mkv")
OUT = os.path.join(D, "H5_v22_vs_bokehglow_test.mp4")


def frames(p):
    pr = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", p, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    while True:
        b = pr.stdout.read(1320 * 480 * 3)
        if len(b) < 1320 * 480 * 3: break
        yield np.frombuffer(b, np.uint8).reshape(480, 1320, 3)


def label(f, s):
    f = f.copy(); cv2.putText(f, s, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(f, s, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2, cv2.LINE_AA); return f


enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1320x964", "-r", "30", "-i", "-",
                        "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
KEEP = {0, 60, 120, 180, 239} | set(range(64, 72))
for i, (a, b) in enumerate(zip(frames(A), frames(B))):
    st = np.vstack([label(a, "v22"), np.full((4, 1320, 3), 40, np.uint8), label(b, "TEST  lens bokeh + per-light glow")])
    enc.stdin.write(st.tobytes())
    if i in KEEP:
        cv2.imencode(".png", st)[1].tofile(os.path.join(SP, f"cmp_{i:03d}.png"))
        th = np.vstack([cv2.resize(a, (440, 160), interpolation=cv2.INTER_AREA), cv2.resize(b, (440, 160), interpolation=cv2.INTER_AREA)])
        cv2.imencode(".png", th)[1].tofile(os.path.join(SP, f"thumb_{i:03d}.png"))
    if i == 120: cv2.imencode(".jpg", st, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(D, "H5_v22_vs_bokehglow_test_f4s.jpg"))
enc.stdin.close(); enc.wait()
print(OUT, os.path.getsize(OUT) / 1e6, "MB")
