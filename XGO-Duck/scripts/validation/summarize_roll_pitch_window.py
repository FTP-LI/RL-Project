"""Count 1 ms loads only during the shifted pulse. Publish per-world summaries for offline recount."""
from pathlib import Path
import numpy as np,csv
root=Path(__file__).resolve().parents[2]
raw=root/'records/evaluations'
out=root/'records/reports/roll-pitch-window'
def main():
    full=[];parts=[];examples=[]
    for name in ['original-a','original-b','candidate-a','candidate-b']:
        folder=raw/("roll-head-load" if name.startswith('original') else "roll-pitch-window")/name/"selected-first/entry"
        z=dict(np.load(folder/'support.npz'))
        with np.load(folder/'window.npz') as w:
            w={k:w[k] for k in ("qvel","actual","ground_contact")}
            m=np.load(folder/'landing.npz')['entry']
            for k in range(629,636):
                i=k-601
                subset=(z['ms']>20*i)&(z['ms']<=20*(i+1))
                if k>632:
                    full.append(dict(arm=name,k=k,n=m.sum(),target=w["actual"][i,m,6].mean(),speed=w['qvel'][i,m,12].mean(),head_bw='',weak_ms='',lost=(~w['ground_contact'][i,m]).sum()))
                    continue
                assert subset.sum()==20
                f=z['force'][subset,:,1]
                full.append(dict(arm=name,k=k,n=m.sum(),target=w['actual'][i,m,6].mean(),speed=w['qvel'][i,m,12].mean(),head_bw=f[:,m].mean(),weak_ms=(f[:,m]<=.01).sum()/m.sum(),lost=(~w['ground_contact'][i,m]).sum()))
            for j in [206,236]:
                for k in range(624,647):
                    start=20*(k-621);end=start+20
                    force=z['force'][:,j,1];whole=z['force'][:,j,0]
                    examples.append(dict(arm=name,world=j,k=k,speed=w['qvel'][k-601,j,12],target=w['actual'][k-601,j,6],
                        weak_ms=(force[start:end]<=.01).sum(),mean_bw=force[start:end].mean(),last_bw=force[end-1],next_bw=force[end],
                        next_whole_bw=whole[end],ground=int(w['ground_contact'][k-601,j])))
            for j in np.flatnonzero(m):
                f=z['force'][160:240,j,1]
                parts.append(dict(arm=name,world=j,head_bw=f.mean(),weak_ms=(f<=.01).sum(),lost=(~w['ground_contact'][28:32,j]).sum(),speed632=w['qvel'][31,j,12]))
            print(name,np.mean([x['head_bw'] for x in full[-7:-3]]),sum(x['weak_ms'] for x in full[-7:-3]),sum(x['lost'] for x in full[-7:-3]))
    for n,t in [('scenes.csv',examples),('window.csv',full),('window-worlds.csv',parts)]:
        with (out/n).open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(t[0]),lineterminator="\n");writer.writeheader();writer.writerows(t)
if __name__=='__main__':main()
