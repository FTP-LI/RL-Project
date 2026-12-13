"""Recompute all five contributions from every possible input ordering, using Python alone."""
from pathlib import Path
import csv,json,itertools
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/rise-knee-inputs'
def rows(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    plan=json.loads((ROOT/'configs/experiments/rise_knee_inputs.json').read_bytes())
    names=list(plan['groups'])
    history={(r['role'],r['world'],r['dt']):r for r in rows(OUT.parent/'rise-knee-history/history.csv')}
    obs=rows(OUT/'inputs.csv')
    assert len(obs)==54
    for r in obs:
        z=history[r['role'],r['world'],r['dt']]
        assert r['k']==z['k'] and z['replace']=='0'
    mixes=rows(OUT/'mixtures.csv')
    factors=rows(OUT/'factors.csv')
    seen=set()
    for mix,r in zip(mixes,factors,strict=True):
        key=tuple(r[k] for k in ['role','world','start','end'])
        assert key==tuple(mix[k] for k in ['role','world','start','end']) and key not in seen
        seen.add(key)
        role,w,a,b=key
        y=[float(mix[f'm{i}']) for i in range(32)]
        assert abs(y[0]-float(history[role,w,a]['left_raw']))<2e-5
        assert abs(y[-1]-float(history[role,w,b]['left_raw']))<2e-5
        amounts=[0.]*5
        for order in itertools.permutations(range(5)):
            mask=0
            for i in order:
                new=mask|(1<<i)
                amounts[i]+=(y[new]-y[mask])/120
                mask=new
        assert abs(sum(amounts)-float(r['delta']))<2e-5
        assert all(abs(x-float(r[k]))<1e-8 for x,k in zip(amounts,names))
        if role=='knee-reversal' and a=='19' and b=='24':
            print(role,w,'delta',round(sum(amounts),3),dict(zip(names,[round(v,3) for v in amounts])))
    assert len(seen)==54 and len({k[:2] for k in seen})==9
    assert {(int(k[2]),int(k[3])) for k in seen}==set(map(tuple,plan['pairs']))
    print('PASS | 54 windows | 1728 outputs | 120 permutations per window')
if __name__=='__main__':main()
