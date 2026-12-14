"""Compare time-matched hip, yaw and total rates against both original runs."""
from pathlib import Path
import csv
import hashlib
import io
import json
import sys

import numpy as np

folder = Path(__file__).resolve().parents[2] / 'records/reports/rise-hip-trial'
m = json.loads((folder / 'receipt.json').read_bytes())
packet = folder / 'states.npz'
assert hashlib.sha256(packet.read_bytes()).hexdigest() == m['packet_hash']
idx = m['worlds'].index(297)
with np.load(packet) as z:
    data = dict(z)


def signals(name):
    def joined(key):
        prior = data[name+'_sub_'+key].astype(float)
        np.testing.assert_array_equal(prior[::5], data[name+'_'+key][:-1, idx])
        return np.vstack([prior, data[name+'_'+key][-1, idx]])

    q, v = joined('q'), joined('v')
    a, b, c, d = q[:, 3:7].T
    up = np.array([2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]).T
    up /= np.sum(q[:, 3:7]**2, axis=1, keepdims=True)
    yaw = (up * v[:, 3:6]).sum(axis=1)
    return dict(Rr=v[:, 16], Ly=v[:, 6], yaw=yaw, speed=np.linalg.norm(v[:, 3:6],axis=1))


def emit(name, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator=chr(10))
    w.writeheader()
    w.writerows(rows)
    dst = folder/(name+'.csv')
    if '--write' in sys.argv:
        dst.write_text(buf.getvalue(), encoding='utf8', newline='')
    assert dst.read_text(encoding='utf8') == buf.getvalue()


def first(mask):
    hits = np.flatnonzero(mask[:-2] & mask[1:-1] & mask[2:])
    return int(hits[0]*4) if hits.size else ''


pairs = [[signals(f'p{i}-{a}') for a in ('a','b','cap')] for i in range(1,5)]
rows, events = [], []
for key in pairs[0][0]:
    arr = np.array([[s[key] for s in batch] for batch in pairs])
    assert arr.shape == (4,3,291) and np.isfinite(arr).all()
    a,b,c = arr.transpose(1,0,2)
    assert np.array_equal(a[:,0],b[:,0]) and np.array_equal(a[:,0],c[:,0])
    tol = np.abs(a-b)+1e-5
    order = (c>np.maximum(a,b)+tol).astype(int)-(c<np.minimum(a,b)-tol).astype(int)
    up = (order==1).all(axis=0)
    down = (order==-1).all(axis=0)
    # A persistent split requires the same two batches to stay opposite.
    split = np.zeros(291, dtype=bool)
    for i in range(4):
        for j in range(4):
            mask = (order[i]==1)&(order[j]==-1)
            split[:-2] |= mask[:-2] & mask[1:-1] & mask[2:]
    hits = np.flatnonzero(split)
    events.append(dict(signal=key, lower_ms=first(down), higher_ms=first(up),
                       split_ms=int(hits[0]*4) if hits.size else ''))
    for t in range(291):
        row = dict(signal=key, ms=t*4, step=362+t//5, offset_ms=4*(t%5))
        for i in range(4):
            for label, val in zip(('a','b','cap'), arr[i,:,t]):
                row[f'p{i+1}_{label}'] = f'{val:.7f}'
            row[f'p{i+1}_dir'] = int(order[i,t])
        rows.append(row)
emit('alignment',rows)
emit('milestones',events)
print('Verified 4 rates at 291 state boundaries for each of 12 trajectories')

# Decompose squared speed exactly, separating yaw from the two tilt axes.
def triplet(field):
    return np.stack([[data[f'p{i}-{arm}_'+field] for arm in ('a','b','cap')]
                     for i in range(1,5)]).astype(float)


points = triplet('sub_contacts')[:,:,:20]
normal = triplet('sub_normal')[:,:,:20]
com = triplet('sub_com')[:,:,:20]
targets = triplet('received')[:,:,:4,idx,10].repeat(5,axis=2)
z_moment = np.cross(points[...,1:4]-com[...,None,:],points[...,4:7])[...,2]+points[...,9]
cols = {'Rr_target':targets}
for foot,code in [('L',2),('R',3)]:
    mask = (points[...,0]==code)&(points[...,6]>0)
    cols[foot+'_N'] = normal[...,code]
    np.testing.assert_allclose((points[...,6]*mask).sum(-1),normal[...,code],atol=4e-6)
    cols[foot+'_contacts'] = mask.sum(-1)
    cols[foot+'_Nm'] = (z_moment*mask).sum(-1)

for key in ('yaw','speed'):
    cols[key] = np.array([[s[key][:20] for s in batch] for batch in pairs])
cols['yaw2'] = cols['yaw']**2
cols['speed2'] = cols['speed']**2
cols['tilt2'] = cols['speed2']-cols['yaw2']
assert cols['tilt2'].min()>=0
early = []
for t in range(20):
    for i in range(4):
        row = dict(batch=i+1,ms=t*4,k=362+t//5)
        for key,x in cols.items():
            a,b,c = x[i,:,t]
            for label,num in [('a',a),('b',b),('cap',c),('change',c-(a+b)*.5)]:
                row[key+'_'+label] = f'{num:.8f}'
        early.append(row)
emit('early',early)
print('Verified 80 matched observations of contact, targets and squared rates')

# Separate a moving pressure centre from a changing resultant force without
# pairing contact indices, which can change even at the same contact count.
mask = (points[...,0] == 2) & (points[...,6] > 0)
weight = mask * points[...,6]
assert np.all(weight.sum(-1)>0)
arm = (points[...,1:3] * weight[...,None]).sum(-2)/weight.sum(-1)[...,None] - com[...,:2]
force = (mask[...,None]*points[...,4:6]).sum(-2)


def cross_z(x,y):
    return x[...,0]*y[...,1]-x[...,1]*y[...,0]


def avg(x):
    return (x[:,2:3]+x[:,:2])*0.5


def diff(x):
    return x[:,2:3]-x[:,:2]


free = cols['L_Nm']-cross_z(arm,force)
parts = dict(position=cross_z(diff(arm),avg(force)),
             force=cross_z(avg(arm),diff(force)), local=diff(free))
np.testing.assert_allclose(sum(parts.values()),diff(cols['L_Nm']),atol=1e-12,rtol=0)
parts['total'] = diff(cols['L_Nm'])
parts['right'] = diff(cols['R_Nm'])
moments = []
for i in range(4):
    for t in range(20):
        row = dict(batch=i+1,ms=t*4)
        for name,x in parts.items():
            for label,num in zip(('a','b','mean'),(*x[i,:,t],x[i,:,t].mean())):
                row[name+'_'+label] = f'{1000*num:.7f}'
        moments.append(row)
emit('moments',moments)
print('Verified 160 paired torque decompositions')
