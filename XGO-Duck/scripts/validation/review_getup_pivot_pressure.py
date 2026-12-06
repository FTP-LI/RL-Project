"""Resolve floor-normal pressure centers relative to the measured whole-body COM."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/getup-pivot-pressure-response'


def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_pivot_pressure_response']
    file=ROOT/node['collection'];assert hashlib.sha256(file.read_bytes()).hexdigest()==node['collection_sha256']
    col=json.loads(file.read_bytes())
    path=file.parent/'pivot-pressure.npz';assert hashlib.sha256(path.read_bytes()).hexdigest()==col['entry_response_sha256']
    rows=[]
    with np.load(path) as z:
        for role in col['branches']:
            select=z['role']==role;k=z['control'][select];m=z['contact_moments'][select]
            positions=z['center_of_mass'][select,:,:2];v=z['qpos'][select];loads=z['load_bw'][select]
            for i,w in enumerate(z['worlds']):
                q=v[:,i,3:7];a,b,c,d=q.T
                heading=np.stack((1-2*(c*c+d*d),2*(b*c+a*d)),axis=1)
                heading/=np.linalg.norm(heading,axis=1)[:,None]
                times=z['time'][select,i];dt=np.diff(times)
                assert np.min(dt)>0 and np.allclose(dt,.002,atol=2e-6) or (np.min(dt)>0 and np.max(dt)<.00401)
                for ctl in np.unique(k):
                    take=k==ctl
                    motion=dict(tilt_deg=np.median(np.rad2deg(np.arccos(np.clip(1-2*(b[take]**2+c[take]**2),-1,1)))),
                        height_mm=1000*np.median(v[take,i,2]))
                    r=dict(role=role,world=int(w),control=int(ctl),elapsed_ms=(int(ctl)-175)*20,**motion)
                    for label,slice_ in [('head',slice(0,1)),('feet',slice(1,3)),('left',slice(1,2)),('right',slice(2,3)),('head_feet',slice(0,3))]:
                        force=m[take,i,slice_,0].sum(axis=1)
                        rp=m[take,i,slice_,1:].sum(axis=1)-positions[take,i]*force[:,None]
                        # Average impulse-weighted signed fore/aft position over this controller interval.
                        r[label+'_fore_mm']=1000*np.sum(rp*heading[take])/force.sum() if force.sum()>1e-6 else ''
                    for j,label in enumerate(('ground','head','left','right')):r[label+'_bw']=loads[take,i,j].mean()
                    rows.append(r)
    write('pressure-by-control.csv',rows)
    assert len(rows)==2*2*151
    for r in rows:
        if r['world']==428 and r['control'] in (175,225,250,275,299,325):
            print(r['role'],r['control'],r['feet_fore_mm'],r['head_bw'],r['left_bw'],r['right_bw'],r['height_mm'])


if __name__=='__main__':main()
