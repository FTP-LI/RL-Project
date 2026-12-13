"""Compare the integrated control to actual hip target logs on all four roll branches."""
import numpy as np
from analyze_walk_speed_tracking import ROOT,read,ROLES,digest
from trigger_walk_stance_route import trigger

def main():
    stage='roll-stance-amplitude'
    for role in ROLES:
        out=ROOT/"records/reports"/stage
        if role!=ROLES[0]:out=out/role
        scores=read(out/'decision.json')
        assert scores['passed']
        for arm in ("candidate-a","candidate-b"):
            folder=ROOT/"records/evaluations"/stage/arm/role/"entry"
            for n in ('hip.npz','window.npz','landing.npz'):
                assert digest(folder/n)==scores["proof"][arm][n]
            with np.load(folder/'window.npz') as t,np.load(folder/'hip.npz') as h,np.load(folder/'landing.npz') as b:
                onset=np.full(896,-1,dtype=int)
                qq=t['qpos'][:,:,3:7];ff=t['foot_contact'];omega=t['angular_velocity'][:,:,1]
                # No episode can have completed 100 successive landing steps by control 663.
                for i,k in enumerate(h["k"]):
                    idx=int(np.flatnonzero(t['k']==k)[0])
                    mask,offset=trigger(onset,k,qq[idx],ff[idx],omega[idx],b['entry'])
                    np.testing.assert_array_equal(mask,h['mask'][i])
                    value=h["before"][i].copy();value[mask]+=offset
                    np.testing.assert_array_equal(value,h["actual"][i])
                np.testing.assert_array_equal(onset,h['onset'])
                print(role,arm,len(h['k']),len(onset),(onset>=0).sum(),"exact")
if __name__=="__main__":main()
