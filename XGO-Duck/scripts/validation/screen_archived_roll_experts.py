"""Check whether the official roll consistently rescues a physically identifiable entrance group."""
import csv
import json
import numpy as np
from pathlib import Path
from review_nominal_skill_composition_handoff import replay
from review_roll_landing_net_progress import read_window
from check_getup_35_transfer import ROOT,checked

OUT=ROOT/'records/reports/roll-policy-entry-screen'


def main():
    g=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['nominal_low_friction_archived_actor_cross']
    src=checked(ROOT/g['collection'],g['collection_sha256']);col=json.loads(src.read_bytes())
    cfg=json.loads(checked(src.parent/'protocol.json',col['protocol_sha256']).read_bytes())
    published=json.loads(checked(ROOT/g['result'],g['result_sha256']).read_bytes())['results']
    with np.load(checked(src.parent/'release-poses.npz',col['release_sha256'])) as f:poses=f['poses']
    out={};rows=[]
    for role,b in col['branches'].items():
        segs=[dict(x,file=name+'/'+x['file']) for name,block in [('shared',col['prefix']),(role,b)] for x in block['chunks'] if x['first']<=1125]
        _,entered,landed,_,_,_=replay(cfg,src.parent,dict(chunks=segs))
        assert int(landed.sum())==published[role]['roll_complete']
        tr=read_window(src.parent,dict(prefix=col['prefix'],branch=b,role=role),list(range(896)),600,600,('quaternion','angular_velocity'))
        q=tr['quaternion'][0];tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,1]**2+q[:,2]**2),-1,1)))
        # Signed lateral lean comes from the trunk-frame projected vertical, independent of heading.
        lean=2*(q[:,2]*q[:,3]+q[:,0]*q[:,1])
        out[role]=(entered,landed,tilt,lean)
    for official,trained in [('original','loaded-roll-only'),('supine-transfer-only','supine-transfer-and-loaded-roll')]:
        a,x,t0,l0=out[official];b,y,t1,l1=out[trained];common=a&b
        groups={'all_shared_entries':common}
        for pose in np.unique(poses):groups[str(pose)]=common&(poses==pose)
        for mask,u,v in [('tilt_over_2deg',t0>2,t1>2),('tilt_at_most_2deg',t0<=2,t1<=2),
                         ('leans_left',l0>0,l1>0),('leans_right',l0<=0,l1<=0)]:
            groups[mask]=common&u&v
        for label,mask in groups.items():
            good=int((mask&x&~y).sum());lost=int((mask&~x&y).sum())
            rows.append(dict(official=official,trained=trained,entry_group=label,shared=int(mask.sum()),
                official_landed=int(x[mask].sum()),trained_landed=int(y[mask].sum()),official_only=good,trained_only=lost,net=good-lost))
    OUT.mkdir(exist_ok=True)
    with (OUT/'matched-entrances.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for r in rows:print(r['trained'],r['entry_group'],r['shared'],r['official_only'],r['trained_only'],flush=True)


if __name__=='__main__':main()
