"""Identify archived recoveries of recurrent scenes with identical stored initialization."""
import csv
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/roll-neck-pulse-timing'
SOURCE=ROOT/'records/reports/roll-midpoint-neck-contact/recurrent-getup-history.csv'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    with SOURCE.open() as f:base=list(csv.DictReader(f))
    worlds=sorted({int(r['world']) for r in base})
    expected_pose={w:next(r['actual'] for r in base if int(r['world'])==w) for w in worlds}
    with np.load(ROOT/'records/evaluations/roll-midpoint-neck-contact/initial.npz') as f:
        q0=f['qpos'];requested=f['requested_pose']
    goals=json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    rows=[];seen=set()
    for stage,node in goals.items():
        if not isinstance(node,dict) or not {'protocol','collection','collection_sha256','protocol_sha256'}<=node.keys():continue
        proto=ROOT/node['protocol'];src=ROOT/node['collection']
        if not proto.is_file() or not src.is_file() or src in seen:continue
        cfg=json.loads(proto.read_bytes());env=cfg.get('environment',{});d=cfg.get('composition',{})
        if (env.get('seed'),d.get('worlds'),d.get('foot_friction'))!=(1257,896,.8):continue
        record=json.loads(src.read_bytes());folder=src.parent
        if not {'branches','release_sha256','initial_sha256'}<=record.keys():continue
        if not any(a.get('controls',0)>=600 for a in record['branches'].values()):continue
        assert sha(src)==node['collection_sha256'] and sha(proto)==node['protocol_sha256']
        with np.load(folder/'initial.npz') as f:
            if not (np.array_equal(f['qpos'],q0) and np.array_equal(f['requested_pose'],requested)):continue
        assert sha(folder/'initial.npz')==record['initial_sha256'] and sha(folder/'release-poses.npz')==record['release_sha256']
        with np.load(folder/'release-poses.npz') as f:actual=f['poses']
        seen.add(src)
        for role,arm in record['branches'].items():
            # Only accept a frame actually recorded in this arm. A later fork can share an earlier prefix.
            chunks=[r for r in arm.get('chunks',[]) if r['first']<=600<=r['last']]
            if not chunks:continue
            row,=chunks;path=folder/role/row['file'];assert sha(path)==row['sha256']
            with np.load(path) as f:
                i=600-row['first'];mode=f['mode'][i];phase=f['roll_phase'][i]
                for w in worlds:
                    if actual[w]!=expected_pose[w]:continue
                    rows.append(dict(stage=stage,role=role,world=w,actual=actual[w],standing=int(mode[w]==1),roll_entered=int(phase[w]==1),
                                     collection=node['collection'],trace=str(path.relative_to(ROOT).as_posix()),trace_sha256=row['sha256']))
    OUT.mkdir(exist_ok=True)
    with (OUT/'archived-getup-entries.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print('Matched stages',len({r['stage'] for r in rows}),'arms',len({(r['stage'],r['role']) for r in rows}))
    for w in worlds:
        cohort=[r for r in rows if r['world']==w];succ=[r for r in cohort if r['standing'] and r['roll_entered']]
        print(w,len(succ),'/',len(cohort),[(r['stage'],r['role']) for r in succ[:2]])

if __name__=='__main__':main()
