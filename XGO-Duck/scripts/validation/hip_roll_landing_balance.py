"""Hip velocities at k639, then mirrored targets read at k640 for both archived replays."""
from analyze_walk_speed_tracking import ROOT,ROLES,table,read,digest
import csv,numpy as np
OUT=ROOT/'records/reports/roll-landing-balance'
def main():
    group=list(csv.DictReader((OUT/'worlds.csv').open()))
    summary=[];allrows=[]
    proof=read(OUT.parent/'roll-neck-support-step/decision.json')
    for role in ROLES:
        for branch in ('full','control-a','control-b'):
            if branch=='full':
                folder=ROOT/'records/evaluations/walk-stance-route'
                path=folder/role/'trace-0601-0700.npz'
                b=read(folder/'collection.json')['branches'][role]
                assert digest(path)==next(v['sha256'] for v in b['chunks'] if v['file']==path.name)
                with np.load(path) as z:
                    vel=z['qvel'][38,:,8];off=~z['ground_contact'][42];target=None
            else:
                f=ROOT/'records/evaluations/roll-neck-support-step'/role/branch/'response.npz'
                assert digest(f)==proof['results'][role]['source'][branch]['response']
                with np.load(f) as z:
                    vel=z['qvel'][15,:,8];off=~z['ground'][19];target=(z['target'][16,:,2]-z['target'][16,:,11])/2
            ids=[int(x['world']) for x in group if x['role']==role and x['branch']==branch]
            for w in ids:
                allrows.append(dict(role=role,branch=branch,world=w,off643=int(off[w]),speed639=vel[w],target640='' if target is None else target[w]))
            for flag in (0,1):
                sub=[w for w in ids if off[w]==flag]
                summary.append(dict(role=role,branch=branch,off643=flag,count=len(sub),speed639=np.median(vel[sub]),
                    target640='' if target is None else np.median(target[sub]),speed_above_9=int((vel[sub]>9).sum())))
    table(OUT/'approach.csv',summary);table(OUT/'hip.csv',allrows)
if __name__=='__main__':main()
