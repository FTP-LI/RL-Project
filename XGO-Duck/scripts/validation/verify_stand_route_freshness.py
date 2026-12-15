"""Independent check with consecutive-frame counters on a range of early and late gaps."""
from recount_stand_route_freshness import out,root,spec,np,hashlib,json,csv
for f,digest in spec['inputs'].items():
    assert hashlib.sha256((out/f).read_bytes()).hexdigest()==digest
cfg=json.loads((root/'configs/experiments/stand_foot_batch.json').read_bytes())
with np.load(out.parent/cfg['reference']/'states.npz') as z:
    ref=z['feet'][:,52:].transpose(2,0,1,3).reshape(-1,2).all(-1)
with (out/'positions.csv').open() as f:rows=list(csv.DictReader(f))
checked=0
for role in spec['roles']:
    with np.load(out/(role+'.npz')) as z:
        vote=ref[z['neighbors']].all(-1);gate=z['gate'];valid=z['flags']==15
    for x in rows:
        start=int(x['step']);src=x['source'];n=int(x['length'])
        if x['role']!=role or start not in [402,407,408,409,410,422,446,447,448,449,450,451,548,549,550]:continue
        streak=np.zeros(896,int);joint=vote[0].astype(int)
        joint=np.where(vote[1],joint+1,0)
        confirmed=np.zeros(896,bool);errors=0;delay=[]
        for i,t in enumerate(range(401,601)):
            good=not start<=t<start+n
            joint=np.where(vote[i+2]&(good or src=='imu'),joint+1,0)
            streak=np.where((joint>=3)&gate[i]&good,streak+1,0)
            new=(~confirmed)&(streak>=150)
            if new.any():
                errors+=int((~valid[i-149:i+1,new].all(0)).sum())
                delay.append((t-550)*20)
            confirmed|=new
        assert confirmed.sum()==int(x['fresh_by600'])
        assert errors==int(x['new_window_fp'])
        assert (str(min(delay)) if delay else '')==x['min_ms']
        assert (str(max(delay)) if delay else '')==x['max_ms']
        checked+=1
print('Checked',checked,'gap configurations across 896 worlds via direct counters')
