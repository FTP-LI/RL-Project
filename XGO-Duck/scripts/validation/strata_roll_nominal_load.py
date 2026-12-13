"""Audit the exploratory hip association and admission in both originals or the frozen trial."""
from pathlib import Path
import csv,json,sys
import numpy as np

root=Path(__file__).resolve().parents[2]
flag='--candidate' in sys.argv
out=root/'records/reports'/('roll-nominal-hip' if flag else 'roll-nominal-load')
raw=root/'records/evaluations'
plan=json.loads((root/'configs/experiments/accepted_route_nominal.json').read_bytes())
groups=plan['seven_command']['groups']
rows=[]
counts=[]
keep=[]
def save(name,data):
    with (out/name).open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(data)
for arm in (['candidate-a','candidate-b'] if flag else ['original-a','original-b']):
    folder=raw/out.name/arm/'selected-first/entry'
    with np.load(folder/'window.npz') as z,np.load(folder/'support.npz') as f,np.load(folder/'boundary.npz') as b,np.load(folder/'landing.npz') as l:
        entered=l['entry']
        keep.append(b['ready'])
        assert entered.sum()==890
        F=f['force'][62:222,:,1]
        assert f['ms'][62]==461 and f['ms'][221]==620
        weak=(F<=.01).sum(axis=0)
        gaps=(~z['ground_contact'][22:31]).sum(axis=0)
        hip=z['qpos'][21,:,18]
        target=z['actual'][17,:,11]
        speed=z['qvel'][17,:,12]
        lower,upper=np.percentile(hip[entered],[25,75])
        peak=np.minimum(z['angle'],z['weighted']).max(axis=0)
        for w in np.flatnonzero(entered):
            rows.append(dict(arm=arm,world=w,command=next(k for k in groups if w in groups[k]),
                  target618=target[w],hip622=hip[w],head_speed618=speed[w],
                  weak_ms=weak[w],missing=gaps[w],effective_peak_740=peak[w],ready=int(keep[-1][w])))
        for label,subset in [('all',entered),('lower',entered&(hip<=lower)),('upper',entered&(hip>=upper))]:
            counts.append(dict(arm=arm,subset=label,n=subset.sum(),hip_rad=hip[subset].mean(),weak_ms=weak[subset].mean(),
                 gap_count=gaps[subset].sum(),mean_missing=gaps[subset].mean(),ready=keep[-1][subset].sum()))
            print(arm,label,*[round(float(x),5) for x in list(counts[-1].values())[2:]])
save('hip.csv',rows)
save('quartiles.csv',counts)
print('paired ready',int((keep[0]&keep[1]).sum()),'discordant',int((keep[0]^keep[1]).sum()))
