"""Locate a persistent angular lead, including the initial tilt-away part of get-up."""
import json
import numpy as np
from analyze_getup_release_turn import ROOT,OUT,read,sha
def audit():
    evidence=read(OUT/'alignment.json');source=ROOT/evidence['source']
    assert sha(source)==evidence['source_sha256']
    raw=read(source);rows={}
    for role in ('original-first','original-repeat'):
        path=source.parent/role/'native-load-torque.npz'
        assert sha(path)==raw['branches'][role]['native_sha256']
        with np.load(path) as z:
            m=(z['control']>=100)&(z['control']<125)
            q=z['sample_qpos'][m].astype(float);f=z['load_bw'][m];ids=list(z['worlds'])
        angle=np.degrees(np.arccos(np.clip(1-2*(q[...,4]**2+q[...,5]**2),-1,1)))
        rows[role]={}
        for w,s in ((297,798),(677,344)):
            i,j=ids.index(w),ids.index(s)
            lead=angle[:,i]-angle[:,j]
            row={}
            for degree in (1,3,5):
                k=int(np.flatnonzero(np.convolve((lead>=degree).astype(int),np.ones(10),'valid')==10)[0])
                row[degree]=dict(ms=(k+1)*2,tilt=angle[k,[i,j]].tolist(),uprighting_speed=((angle[k-1,[i,j]]-angle[k,[i,j]])/.002).tolist(),head_left_right=f[k,[i,j],1:4].tolist())
            rows[role][w]=row
    (OUT/'tilt-lead.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':audit()

