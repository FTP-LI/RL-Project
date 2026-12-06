"""Compare two unchanged GPU replays on their shared 2 ms clock, preserving contact row order."""
import json
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save

OUT=ROOT/'records/reports/getup-right-replay'


def contacts(z,i,w):
    a=0 if i==0 else z['ends'][i-1]
    b=z['ends'][i]
    keep=z['world'][a:b]==w
    return [z[k][a:b][keep] for k in ('pair','pos','address')]


def compare(left,right):
    p,x,addr=left;q,y,addr2=right
    pk=list(map(tuple,p.tolist()));qk=list(map(tuple,q.tolist()))
    if Counter(pk)!=Counter(qk):return 'different-pairs',None,None
    mapping=np.zeros(len(pk),dtype=int)
    for key in set(pk):
        ai=np.array([j for j,k in enumerate(pk) if k==key])
        bi=np.array([j for j,k in enumerate(qk) if k==key])
        cost=np.linalg.norm(x[ai,None]-y[bi],axis=2)
        a,b=linear_sum_assignment(cost);mapping[ai[a]]=bi[b]
    error=float(np.max(np.linalg.norm(x-y[mapping],axis=1),initial=0))
    changed=bool(np.any(addr!=addr2[mapping]))
    return ('same-order' if np.array_equal(mapping,np.arange(len(pk))) else 'permuted'),error,changed


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_right_replay_probe']
    path=checked(ROOT/node['collection'],node['collection_sha256'])
    raw=json.loads(path.read_bytes());roles=['original-first','original-repeat'];data=[]
    for role in roles:
        br=raw['branches'][role];sub=path.parent/role
        with np.load(checked(sub/'solver-order.npz',br['solver_order_sha256'])) as z:data.append(dict(z))
    a,b=data
    assert len(a['ends'])==len(b['ends'])==210
    np.testing.assert_array_equal(a['world_ids'],b['world_ids'])
    rows=[];summary=[]
    for j,w in enumerate(a['world_ids']):
        subset=[]
        for i in range(210):
            c1,c2=contacts(a,i,w),contacts(b,i,w)
            order,dist,changed=compare(c1,c2)
            row=dict(scene=int(w),release_ms=2*(i+1),contacts_a=len(c1[0]),contacts_b=len(c2[0]),order=order,
                max_contact_distance_m=dist,matched_constraint_addresses_changed=changed)
            for name in ('motor','qpos','qvel'):
                row[name+'_max_abs']=float(np.max(np.abs(a[name][i,j]-b[name][i,j])))
            subset.append(row);rows.append(row)
        def first(test):
            return next((r['release_ms'] for r in subset if test(r)),None)
        s=dict(scene=int(w),first_permutation_ms=first(lambda r:r['order']=='permuted'),
            first_different_pairs_ms=first(lambda r:r['order']=='different-pairs'),
            first_different_address_ms=first(lambda r:r['matched_constraint_addresses_changed']),
            first_position_gap_over_1um_ms=first(lambda r:(r['max_contact_distance_m'] or 0)>1e-6))
        for name in ('motor','qpos','qvel'):
            for tag,threshold in [('bit',0),('1e5',1e-5),('1e3',1e-3)]:
                s[f'first_{name}_{tag}_ms']=first(lambda r:r[name+'_max_abs']>threshold)
        summary.append(s)
    save(OUT,'physics-steps.csv',rows);save(OUT,'first-differences.csv',summary)
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if os.getenv('XGO_FIGURE_STYLE'):
        from kernel import apply_figure_style
        apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(7.2,4.6),layout='constrained')
    for w in (562,836):
        sel=[r for r in rows if r['scene']==w]
        for ax,key in zip(axes,('qvel_max_abs','motor_max_abs')):
            x=[r['release_ms'] for r in sel if r[key]>0]
            y=[r[key] for r in sel if r[key]>0]
            ax.semilogy(x,y,label=str(w))
    for ax in axes:
        ax.axvline(60,color='gray',ls='--',lw=1);ax.axhline(.001,color='gray',ls=':',lw=.8)
        ax.set_xlim(0,420)
    axes[0].set_ylabel('Max. state velocity gap')
    axes[1].set_ylabel('Max. actuator input gap')
    axes[0].legend(title='Scene',frameon=False);axes[1].set_xlabel('Time after release (ms)')
    fig.savefig(OUT/'parent-drift.png',dpi=150);plt.close(fig)
    print(summary[:2])


if __name__=='__main__':main()
