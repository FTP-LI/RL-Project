"""Verify the public masks and totals without simulation packages."""
import csv,json,hashlib
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'records/reports/roll-factor-check'
def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
def main():
    m=read('models')
    assert len(m)==6 and len(set(x['model_sha256'] for x in m))==2
    assert len(set(x['model_sha256'] for x in m[:4]))==len(set(x['model_sha256'] for x in m[4:]))==1
    results=read('summary');groups=read('groups');cases=read('worlds')
    proofs=json.loads((OUT/'evidence.json').read_bytes())
    base=proofs['original-a']['snapshot']
    assert base['physical']['counters']==[608,3040]
    assert len(results)==6 and len(groups)==42 and len(cases)==5376
    controls={}
    for t in results:
        tag=t['arm']
        receipt=proofs[tag]
        assert receipt['snapshot']==base
        w=[x for x in cases if x['arm']==tag]
        assert {int(x['world']) for x in w}==set(range(896))
        assert sum(int(x['entry']) for x in w)==int(t['entered'])
        assert sum(int(x['eligible']) for x in w)==int(t['eligible'])>=812
        assert int(t['eligible'])>=.95*int(t['entered'])
        assert float(t['voltage'])==(7.4 if tag=='supply' else 7.7)
        assert float(t['mu'])==(1 if tag=='floor' else .8)
        assert float(t['push'])=={'left':.08,'right':-.08}.get(tag,0.)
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
    assert clip['sha256']==hashlib.sha256((OUT/'factors.mp4').read_bytes()).hexdigest() and len(clip['steps'])==clip['frames']
    print('PASS | six restored branches | 5376 records | 42 command groups')
if __name__=='__main__':main()
