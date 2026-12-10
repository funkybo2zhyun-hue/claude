import json,numpy as np
g={}; exec(open('scripts/v1_render.py',encoding='utf8').read().replace("if __name__=='__main__':",'if False:'),g)
T=g['T']; BL=g['BL']; BP=g['BP']; STR=g['STR']
mid={}
for k,x in (('S1',1320),('S2',1000),('S3',1230)):
    ys=[float(g['disp'](k,np.array([float(x)]),t)[1][0]) for t in range(0,T,3)]
    mid[k]=dict(x=x,dy_min=round(min(ys),1),dy_max=round(max(ys),1))
bul=[]
for i,(b,p) in enumerate(zip(BL,BP)):
    ang=[float(g['angle'](i,t)) for t in range(0,T,3)]
    bul.append(dict(id=b['id'],state=b['state'],string=p['string'],cord_len_px=round(p['L'],1),own_cycles_per_loop=p['n'],
        own_period_s=round(T/p['n']/60,2),own_amp_deg=round(p['amp_own'],2),drive_gain=round(1.0*p['kdrive'],2),lag_frames=p['lag'],
        phase_rad=round(p['ph'],3),pulse_gain=p['gain'],angle_range_deg=[round(min(ang),2),round(max(ang),2)]))
P=dict(loop=dict(frames=T,fps=60,seconds=round(T/60,3),bpm=105.47,bars=16,beat_frames=round(T/64,3),direction='forward only, every motion has integer cycles per loop'),
 strings={k:dict(v) for k,v in STR.items()}, string_midspan_dy_px=mid,
 strings_note='dy = (m1+breath)*sin(pi*s) + m2*sin(2*pi*s), dx = hx*(...). m1 = a1*sin(k1) + a1b*sin(k1b) (gust partial), m2 = a2*sin(k2); S2 rests on the pole at x=1905 (two spans S2/S2b); S3 hangs from S2 on the left and follows it 60-100% plus its own sway',
 bulbs=bul,
 bulbs_note='pendulum about the cord attach point: angle = own sine (integer cycles) + drive_gain * attach vertical velocity (lag) / max; rotation with Lanczos clamped to local min/max (no ringing)',
 beat=dict(downbeat_bars1_12=0.18,downbeat_bars13_16=[0.19,0.21,0.23,0.25],beat3=0.18,beats2_4=0.08,attack_frames=2,decay_tau_frames=8,
   travel='pulse runs along each string left to right: delay = u*beat',lit_low_gain=0.5,unlit=['B02','B15','B27','B32','B34','B13 dim','B42 empty']),
 glow='measured plate halo split per bulb (3-gaussian responsibilities, NNLS fit) plus fine detail to the nearest bulb; moves and rotates with its bulb, scaled with the bulb brightness; tone: identity to 0.92 linear, tanh shoulder above',
 floor=dict(amount='+-6%',lag_frames=4,sigma_px=320),
 windows=[dict(id=w['id'],off_at_s=round(w['start']/60,2),off_for_s=round(w['dur']/60,2),fade_s=0.5) for w in g['WINS']])
json.dump(P,open('stage2/params.json','w',encoding='utf8'),indent=1,ensure_ascii=False)
print(json.dumps(mid)); print([ (b['id'],b['angle_range_deg']) for b in bul[:6]])
