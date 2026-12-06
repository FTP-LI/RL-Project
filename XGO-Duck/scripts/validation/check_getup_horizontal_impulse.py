"""Project archived native ground forces onto the horizontal heading at the 35-degree crossing."""
import csv
import json
import numpy as np
from check_getup_35_transfer import ROOT,checked
from verify_getup_rebound import save


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['getup_turn_window_probe']
    path=checked(ROOT/node['collection'],node['collection_sha256']);raw=json.loads(path.read_bytes())
    crossings=ROOT/'records/reports/getup-turn-window/crossings.csv'
    with crossings.open() as f:at={(r['role'],int(r['scene'])):int(r['ms']) for r in csv.DictReader(f) if r['gate']=='35'}
    rows=[]
    for role,br in raw['branches'].items():
        sub=path.parent/role
        with np.load(checked(sub/'solved-wrench.npz',br['wrench_sha256'])) as z:
            contacts=z['contacts'];rot=z['rot'];ids=z['worlds'];norm=z['normal_n'];k=z['control']
        np.testing.assert_array_equal(k,np.repeat(np.arange(115,132),10))
        clocks=302+2*np.arange(len(k))
        forces=contacts[...,4:7];group=contacts[...,0]
        mask=forces[...,2]>0
        np.testing.assert_allclose((forces[...,2]*mask).sum(-1),norm[...,0],atol=.0001)
        for j,w in enumerate(ids):
            ms=at[role,w];zero=np.flatnonzero(clocks==ms).item()
            fwd=rot[zero,j,:2,0].astype(float);fwd/=np.linalg.norm(fwd)
            along=forces[:,j,:,:2]@fwd
            for start,end in [(-150,-140),(-140,-120),(-120,-80),(-80,-40),(-40,0)]:
                use=(clocks>ms+start)&(clocks<=ms+end)
                assert use.sum()==(end-start)//2
                row=dict(role=role,scene=w,from_ms=start,to_ms=end)
                for gid,label in enumerate(('other','head','left','right')):
                    row[label+'_Ns']=.002*(along*(group[:,j]==gid)*mask[:,j])[use].sum()
                head=(group[:,j]==1)&mask[:,j]
                row['head_up_Ns']=.002*(forces[:,j,:,2]*head)[use].sum()
                row['head_contact_ms']=2*head[use].any(axis=1).sum()
                row['head_forward_per_up']=row['head_Ns']/row['head_up_Ns'] if row['head_up_Ns']>0 else ''
                row['total_Ns']=.002*(along*mask[:,j])[use].sum()
                assert abs(row['total_Ns']-sum(row[k+'_Ns'] for k in ('other','head','left','right')))<1e-6
                rows.append(row)
    parts=[]
    for role in raw['branches']:
        for f,s in ((297,798),(677,344)):
            for start in (-150,-140,-120,-80,-40):
                a,b=[next(r for r in rows if r['role']==role and r['scene']==w and r['from_ms']==start) for w in (f,s)]
                if min(a['head_up_Ns'],b['head_up_Ns'])<=0:continue
                ra,rb=a['head_forward_per_up'],b['head_forward_per_up'];na,nb=a['head_up_Ns'],b['head_up_Ns']
                normal=(nb-na)*(ra+rb)/2;ratio=(rb-ra)*(na+nb)/2
                assert np.isclose(normal+ratio,b['head_Ns']-a['head_Ns'])
                parts.append(dict(role=role,focus=f,reference=s,from_ms=start,to_ms=a['to_ms'],
                    head_gap_Ns=b['head_Ns']-a['head_Ns'],vertical_impulse_term_Ns=normal,force_ratio_term_Ns=ratio))
    save(ROOT/'records/reports/getup-swing-step','head-impulse-parts.csv',parts)
    save(ROOT/'records/reports/getup-swing-step','horizontal-impulse.csv',rows)


if __name__=='__main__':main()
