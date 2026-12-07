"""Separate airborne forward rotation, lateral tilt discount and backward rotation over common times."""
import csv
import json
import numpy as np
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from roll_metrics import progress

def main():
    key='supine_release_roll_actor'
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    source=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(source.read_bytes())
    folder=source.parent;out=ROOT/'records/reports/supine-release-roll-actor'
    decision=json.loads((out/'decision.json').read_bytes());roles=list(decision['roles'])
    losses=decision['supine_losses']
    if not losses:return
    with (out/'world-results.csv').open() as f:result=list(csv.DictReader(f))
    landed={role:{int(r['world']) for r in result if r['role']==role and int(r['landed'])} for role in roles}
    worlds=sorted(int(r['world']) for r in result if r['role']==roles[-1] and r['actual_pose']=='supine' and int(r['entered']))
    streams={}
    for role in roles:
        values={k:[] for k in ('quaternion','ground_contact','roll_phase')}
        for part in col['branches'][role]['chunks']:
            lo=max(600,part['first']);hi=min(690,part['last'])
            if lo>hi:continue
            with np.load(checked(folder/role/part['file'],part['sha256'])) as z:
                ids=slice(lo-part['first'],hi-part['first']+1)
                for k in values:values[k].append(z[k][ids][:,worlds])
        streams[role]={k:np.concatenate(v) for k,v in values.items()}
        assert streams[role]['quaternion'].shape==(91,len(worlds),4)
    # Step 600 is restored after that step's trace was recorded. All branches start at the first branch's physical state.
    for role in roles[1:]:
        for k in streams[role]:streams[role][k][0]=streams[roles[0]][k][0]
    rows=[];windows=[]
    for role,stream in streams.items():
        geom,supported,rot=progress(stream);dg=np.rad2deg(np.diff(geom,axis=0));ds=np.rad2deg(np.diff(supported,axis=0))
        flight=~stream['ground_contact'][1:]
        airborne=np.maximum(dg,0)*flight;off_axis=np.maximum(dg-ds,0)*(~flight);reverse=np.minimum(dg,0)
        np.testing.assert_allclose(ds,np.maximum(dg,0)-airborne-off_axis+reverse,atol=1e-9)
        for j,w in enumerate(worlds):
            all_roll=np.logical_and.reduce([s['roll_phase'][:-1,j]==1 for s in streams.values()])
            end=int(np.where(~all_roll)[0][0]) if not all_roll.all() else len(all_roll)
            for a,b in ((0,15),(15,30),(30,45),(45,60),(60,75),(75,90)):
                b=min(b,end)
                if a>=b:continue
                sl=slice(a,b)
                windows.append(dict(world=w,role=role,first_ms=20*a,last_ms=20*b,
                    forward_deg=np.maximum(dg[sl,j],0).sum(),airborne_forward_deg=airborne[sl,j].sum(),
                    off_axis_discount_deg=off_axis[sl,j].sum(),backward_deg=reverse[sl,j].sum(),supported_net_deg=ds[sl,j].sum()))
            if w!=losses[0]:continue
            for i in range(end):
                rows.append(dict(world=w,role=role,ms=(i+1)*20,ground=int(not flight[i,j]),
                    geometric_deg=np.rad2deg(geom[i+1,j]),supported_deg=np.rad2deg(supported[i+1,j]),
                    airborne_deg=airborne[i,j],off_axis_deg=off_axis[i,j],backward_deg=reverse[i,j]))
    groups={'both_controls_only':set(losses),'all_three_landed':set.intersection(*landed.values())&set(worlds)}
    keyed={(r['world'],r['role'],r['first_ms']):r for r in windows}
    stats=[]
    for cohort,ids in groups.items():
        for t in range(0,1800,300):
            excess=[]
            for w in ids:
                r=[keyed.get((w,role,t)) for role in roles]
                if any(x is None or x['last_ms']!=t+300 for x in r):continue
                excess.append(r[2]['airborne_forward_deg']-max(x['airborne_forward_deg'] for x in r[:2]))
            if excess:stats.append(dict(cohort=cohort,first_ms=t,last_ms=t+300,scenes=len(excess),
                more_airborne_than_both=int(np.sum(np.array(excess)>1e-6)),median_excess_deg=float(np.median(excess))))
    write_rows(out/'airborne-comparison.csv',stats)
    write_rows(out/'support-windows.csv',[r for r in windows if r['world'] in losses])
    write_rows(out/'first-lost-roll.csv',rows)
    print('Cases:',losses,'matched entrances:',len(worlds))
if __name__=='__main__':main()
