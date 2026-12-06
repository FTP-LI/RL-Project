"""Compare self contacts and floor penetration in planned and measured physical poses."""
import csv
import json
from pathlib import Path
import numpy as np
import mujoco
from screen_getup_upright_stance import geometry,ROOT,checked

OUT=ROOT/'records/reports/getup-support-path-physical'


def main():
    folder=ROOT/'records/evaluations/getup-support-path-physical';cfg=json.loads((folder/'protocol.json').read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    floor=np.flatnonzero(model.geom_type==mujoco.mjtGeom.mjGEOM_PLANE).item()
    role='supported-rise';sub=folder/role;rows=[]
    def scan(q,world,k,source):
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        block=[]
        for c in data.contact:
            if c.dist>=0:continue
            a,b=map(int,c.geom);body=[model.body(int(model.geom_bodyid[g])).name for g in (a,b)]
            block.append(dict(world=world,control=k,source=source,floor=int(floor in (a,b)),
                body_a=body[0],body_b=body[1],geom_a=model.geom(a).name,geom_b=model.geom(b).name,depth_mm=-1000*float(c.dist)))
        return block
    for p in sorted((sub/'pivot-journal').glob('supported-rise-*.npz')):
        w=int(p.stem.split('-')[-1])
        with np.load(p) as s:plan=s['planned_qpos']
        end=175+len(plan)-1
        for i,q in enumerate(plan):rows.extend(scan(q,w,175+i,'planned'))
        for part in sorted(sub.glob('trace-*.npz')):
            with np.load(part) as z:
                controls=z['control'];idx=np.flatnonzero((controls>=175)&(controls<=min(end+25,550)))
                if not len(idx):continue
                poses=z['qpos'][idx,w]
                for k,q in zip(controls[idx],poses):rows.extend(scan(q,w,int(k),'measured'))
        for source in ('planned','measured'):
            own=[r for r in rows if r['world']==w and not r['floor'] and r['source']==source and r['control']==end]
            print(w,source,sorted([(r['body_a'],r['body_b'],round(r['depth_mm'],2)) for r in own],key=lambda t:-t[-1])[:3],flush=True)
    with (OUT/'self-floor-contacts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
