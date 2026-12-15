"""Verify frame positions, plotted rates and force sources independently of the renderer."""
from recount_rise_pivot_contact import out,json,sha,load,np,csv
from turn_rise_contact_pair import derive
import struct
info=json.loads((out/'film.json').read_bytes())
meta=json.loads((out/'receipt.json').read_bytes())
assert info['fps']==12 and info['order']==[0,3,1,2]
assert info['source']==meta['traces']['297']
z=load(out/'297.npz',info['source'])
assert [meta['order'][j] for j in info['order']]==['original-a','original-b','alternate-a','alternate-b']
for f,h in info['hashes'].items():
    assert sha(out/f)==h
    if f.endswith('.png'):assert struct.unpack('>II',(out/f).read_bytes()[16:24])==(1280,688)
expected=[i for i in range(320) if 120<=i<=195 or i%5==0 or i==319]
assert info['frames']==[i for i in expected for _ in range(8 if i in {150,155,173} else 1)]
with (out/'solves.csv').open() as f:data=[r for r in csv.DictReader(f) if r['tag']=='297']
for j,arm in enumerate(meta['order']):
    rows=[r for r in data if r['arm']==arm];sub=z['sub'][j,50:].astype(float)
    rates=derive(sub[:,:21],sub[:,21:41])[0]
    assert len(rows)==320
    for i,r in enumerate(rows):
        assert int(r['k'])==360+i//5 and int(r['ms'])==i%5*4
        for k in ['line','spin']:assert abs(float(r[k])-rates[k][i])<1.e-7
        pts=z['contacts'][j,i,:z['count'][j,i]].astype(float)
        for side,kind in [('L',2),('R',3)]:
            assert abs(float(r[side+'_N'])-sum(pts[pts[:,0]==kind,6]))<1.e-7
        torque=np.cross(pts[:,1:4]-z['com'][j,i],pts[:,4:7])[:,2]+pts[:,9]
        assert abs(float(r['torque'])-torque.sum())<1.e-7
print('Verified',len(info['frames']),'frames and',len(data),'source positions, foot loads and moments.')
