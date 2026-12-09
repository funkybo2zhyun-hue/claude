# 진또배기 tempo: whole-song beat tracking (librosa), every beat interval checked, sections by RMS energy.
import librosa, numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wav, outd = sys.argv[1], sys.argv[2]
y, sr = librosa.load(wav, sr=22050, mono=True); hop = 256
dur = len(y) / sr
oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
# global tempo candidates
tg = librosa.feature.tempo(onset_envelope=oenv, sr=sr, hop_length=hop, aggregate=None)
tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=hop, units='time', tightness=100)
bt = np.asarray(beats); ibi = np.diff(bt)
# local tempo over time (8 s windows)
tl = librosa.feature.tempo(onset_envelope=oenv, sr=sr, hop_length=hop, aggregate=None, ac_size=8.0)
tt = librosa.times_like(tl, sr=sr, hop_length=hop)
# robust BPM: linear fit of beat times over the steady part (IBI within 12% of median)
med = np.median(ibi); ok = np.abs(ibi - med) < 0.12 * med
idx = np.arange(len(bt)); A = np.c_[idx, np.ones_like(idx)]
# fit on beats whose neighbours are steady
good = np.r_[ok, ok[-1]] & np.r_[ok[0], ok]
k, b0 = np.linalg.lstsq(A[good], bt[good], rcond=None)[0]
resid = bt - (k * idx + b0)
# meter: compare beat-synchronous onset/low-frequency energy per position mod 3 and mod 4
S = np.abs(librosa.stft(y, hop_length=hop)); fr = librosa.fft_frequencies(sr=sr)
low = S[fr < 150].sum(0); bf = librosa.time_to_frames(bt, sr=sr, hop_length=hop); bf = bf[bf < len(low)]
lb = np.array([low[max(f - 2, 0):f + 3].max() for f in bf]); ob = np.array([oenv[max(f - 2, 0):f + 3].max() for f in bf])
def accent(v, m):
    return [float(np.mean(v[p::m])) for p in range(m)]
a4 = accent(lb, 4); a3 = accent(lb, 3)
dp = int(np.argmax(a4))
# sections: RMS energy smoothed, novelty from chroma+mfcc self-similarity
rms = librosa.feature.rms(y=y, hop_length=hop)[0]; rt = librosa.times_like(rms, sr=sr, hop_length=hop)
mf = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=13); ch = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
F = librosa.util.sync(np.vstack([librosa.util.normalize(mf, axis=1), ch]), bf, aggregate=np.median)
bounds = librosa.segment.agglomerative(F, 9); bsec = bt[np.clip(bounds, 0, len(bt) - 1)]
with open(f'{outd}/jindo_bpm.txt', 'w', encoding='utf-8') as f:
    P = lambda *a: (print(*a), print(*a, file=f))
    P(f'source: src/jindo.mp4 (audio {dur:.2f} s), librosa {librosa.__version__}, hop {hop}/{sr}')
    P(f'beat_track tempo {float(np.atleast_1d(tempo)[0]):.2f} BPM, {len(bt)} beats, first beat {bt[0]:.3f} s, last {bt[-1]:.3f} s')
    P(f'beat-time linear fit (steady beats {good.sum()}/{len(bt)}): period {k:.5f} s = {60 / k:.2f} BPM; residual rms {resid[good].std() * 1000:.1f} ms, max |res| {np.abs(resid[good]).max() * 1000:.1f} ms')
    P(f'IBI median {med:.4f} s ({60 / med:.2f} BPM); p5 {np.percentile(ibi, 5):.4f} p95 {np.percentile(ibi, 95):.4f}; off-grid intervals {int((~ok).sum())}')
    P(f'global tempo frame candidates (median) {np.median(tg):.2f}')
    P(f'meter: low-band accent by beat mod 4 {np.round(a4, 1).tolist()} mod 3 {np.round(a3, 1).tolist()} -> strongest mod-4 position {dp}')
    P(f'4/4 bar period {4 * k:.4f} s; first downbeat (beat index {dp}) at {bt[dp]:.3f} s')
    P('local tempo (8 s window), every 10 s: ' + ', '.join(f'{t:.0f}s:{tl[np.argmin(np.abs(tt - t))]:.1f}' for t in np.arange(0, dur, 10)))
    P('section boundaries (beat-synchronous MFCC+chroma clustering): ' + ', '.join(f'{s:.1f}' for s in bsec))
    P('RMS (dB) per 10 s: ' + ', '.join(f'{t:.0f}s:{20 * np.log10(rms[(rt >= t) & (rt < t + 10)].mean() + 1e-9):.1f}' for t in np.arange(0, dur, 10)))
    P('irregular intervals (time: IBI s): ' + ', '.join(f'{bt[i]:.2f}:{ibi[i]:.3f}' for i in np.nonzero(~ok)[0][:60]))
fig, ax = plt.subplots(3, 1, figsize=(18, 9), sharex=True)
ax[0].plot(rt, 20 * np.log10(rms + 1e-9), lw=0.6); ax[0].set_ylabel('RMS dB')
for s in bsec: [a.axvline(s, c='r', lw=0.8, alpha=0.6) for a in ax]
ax[1].plot(librosa.times_like(oenv, sr=sr, hop_length=hop), oenv, lw=0.4); ax[1].vlines(bt, 0, oenv.max(), color='g', lw=0.3); ax[1].set_ylabel('onset + beats')
ax[2].plot(bt[1:], 60 / ibi, '.', ms=3); ax[2].plot(tt, tl, lw=0.8); ax[2].axhline(60 / k, c='k', ls='--'); ax[2].set_ylabel('BPM'); ax[2].set_ylim(40, 220); ax[2].set_xlabel('s')
fig.tight_layout(); fig.savefig(f'{outd}/jindo_bpm.png', dpi=90)
np.savetxt(f'{outd}/jindo_beats.txt', bt, fmt='%.4f')
