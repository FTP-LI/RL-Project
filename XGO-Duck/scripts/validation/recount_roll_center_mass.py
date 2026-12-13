"""Verify the public masks and totals without simulation packages."""
import csv,json,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'records/reports/roll-center-mass'
def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    mass=read('mass')
    assert len(mass)==3
    for row in mass:
        f=lambda k:float(row[k])
        on=row['arm']=='payload'
        assert abs(f('total_after')-f('total_before')-f('added'))<2e-6
        assert abs(f('trunk_after')-f('trunk_before')-f('added'))<2e-6
        assert abs(f('added')-f('total_before')*(.05 if on else 0))<2e-6
        assert f('inertia_delta')==0 and (f('inverse_delta')>1e-5)==on
    results=read('summary');groups=read('groups');cases=read('worlds')
    proofs=json.loads((OUT/'evidence.json').read_bytes())
    base=proofs['original-a']['snapshot']
    assert base['physical']['counters']==[608,3040]
    assert len(results)==3 and len(groups)==21 and len(cases)==2688
    controls={}
    for t in results:
        tag=t['arm']
        receipt=proofs[tag]
        assert receipt['snapshot']==base
        w=[x for x in cases if x['arm']==tag]
        assert {int(x['world']) for x in w}==set(range(896))
        assert sum(int(x['entry']) for x in w)==int(t['entered'])
        assert int(t['entered'])==887
        if receipt['status']=='guarded':
            assert float(t['peak_depth_mm'])>5 and t['angle']==t['hold']=='' and t['guarded']
            print(tag,'guarded',t['guarded']);continue
        assert int(t['last'])==815 and receipt['solver']==2590
        assert float(t['peak_depth_mm'])<=5
        scores={}
        for group in (x for x in groups if x['arm']==tag):
            selected=[x for x in w if x['command']==group['command']]
            assert len(selected)==128
            for field in ('angle','hold'):
                assert int(group[field])==sum(int(x[field]) for x in selected)
                scores[group['command'],field]=int(group[field])
        for field in ('angle','hold'):
            assert int(t[field])==sum(int(x[field]) for x in w)
        assert len(scores)==14
        if tag.startswith('original'):controls[tag]=scores
        missed=[k for k,v in scores.items() if len(controls)==2 and v<max(r[k] for r in controls.values())]
        print(tag,t['angle'],t['hold'],('below better control '+str(missed) if not tag.startswith('original') else 'control'))
    clip=json.loads((OUT/'clip.json').read_bytes())
    assert clip['sha256']==hashlib.sha256((OUT/'mass.mp4').read_bytes()).hexdigest() and len(clip['steps'])==clip['frames']
    print('PASS | three restored branches | 2688 records | 21 command groups')
if __name__=='__main__':main()
