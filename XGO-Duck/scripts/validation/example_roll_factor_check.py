"""Pick the lowest-numbered case held by both originals and missed in a perturbed run."""
import csv
import numpy as np
from analyze_walk_speed_tracking import ROOT,table,dump
OUT=ROOT/'records/reports/roll-factor-check'
RAW=ROOT/'records/evaluations'/OUT.name
def main():
    with (OUT/'worlds.csv').open() as f:rows=list(csv.DictReader(f))
    arms=['original-a','original-b','left','right','supply','floor']
    passed=[{int(x['world']) for x in rows if x['arm']==tag and x['hold']=='1'} for tag in arms]
    both=passed[0]&passed[1]
    ids=sorted(both-set.intersection(*(p for p in passed[2:] if p)))
    w=ids[0] if ids else min(both)
    states={};trace=[]
    for arm in arms:
        t=dict(np.load(RAW/arm/'response.npz'))
        states[arm]=t['qpos'][:,w]
        for j,k in enumerate(t['k']):
            trace.append(dict(arm=arm,world=w,k=k,left=int(t['feet'][j,w,0]),right=int(t['feet'][j,w,1]),
                angle=int(t['early'][j,w]),best=int(t['dwell'][:j+1,w].max()),vin=t['supply'][j,w]))
    table(OUT/'example.csv',trace)
    np.savez_compressed(OUT/'example.npz',**states)
    print('example',w,[w in mask for mask in passed])
if __name__=='__main__':main()
