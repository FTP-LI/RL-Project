"""Check the sole changed physical parameter without constructing a simulator or issuing a command."""
from analyze_walk_speed_tracking import ROOT,read,digest,dump
import numpy as np
def main():
    source=ROOT/'configs/experiments/walk_stance_route.json'
    plan=read(source)
    frozen=read(ROOT/'project.json')["goal_execution"]["walk_stance_route"]
    assert digest(source)==frozen["protocol_sha256"]
    entry=plan['friction_development']
    proof=read(ROOT/entry['zero_verification'])
    assert proof['seed']==plan['environment']['seed']==1257
    low=ROOT/entry['startup_fields']
    nominal=low.parent.parent/'nominal'/'physical-fields.npz'
    for k,n in [('nominal',nominal),('lower-friction',low)]:
        assert digest(n)==proof["arms"][k]["fields_sha256"]
    ids=proof['expanded_model']['foot_geom_ids']
    assert ids==[12,30]
    with np.load(low) as a,np.load(nominal) as b:
        assert sorted(a.files)==sorted(b.files)
        for name in a.files:
            x,y=a[name],b[name]
            if name=='expanded_geom_friction':
                assert x.shape==y.shape==(896,31,3)
                assert np.all(x[:,ids,0]==np.float32(.8)) and np.all(y[:,ids,0]==1.)
                expected=x.copy()
                expected[:,ids,0]=1.
                np.testing.assert_array_equal(expected,y)
                changed=int((x!=y).sum())
            else:np.testing.assert_array_equal(x,y)
        fields=sorted(a.files)
    assert changed==1792
    dump(ROOT/"records/reports/walk-stance-nominal/preflight.json",
         dict(source=digest(source),nominal=digest(nominal),low=digest(low),fields=fields,
              foot_geometry_ids=ids,changed_coefficients=changed,seed=1257,worlds=896,hardware_io=False,physics_steps=0))
    print("PASS",len(fields),"arrays",changed,"changed coefficients")
if __name__=="__main__":main()
