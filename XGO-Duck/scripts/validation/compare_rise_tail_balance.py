"""One-factor comparison. Preserve the original if a full plan was already available."""
from contextlib import contextmanager
from trace_rise_tail_balance import (
    out,source,spec,cfg,live,rear,np,mujoco,json,csv,patch,Path,hashlib,ProcessPoolExecutor,get_context
)
plan=json.loads(Path('records/experiments/rise-tail-balance/test.json').read_bytes())
normal_limit=live.limit_trunk_angle


@contextmanager
def sole_reserve(model,data,maximum_deg):
    # The existing pose transition fixes the first rearward pose. Create reserve
    # in its upstream leg solve instead of translating the finished free base.
    with normal_limit(model,data,maximum_deg):
        solve=live.finish.least_squares
        meshes={}
        for side in ('left','right'):
            g=model.geom('robot/'+side+'_foot_collision').id
            m=model.geom_dataid[g]
            a=model.mesh_vertadr[m]
            meshes[g]=model.mesh_vert[a:a+model.mesh_vertnum[m]]

        def wrap(fun,x0,**kwargs):
            def residual(x):
                base=fun(x)
                floor=np.array([(v@data.geom_xmat[g].reshape(3,3)[2]).min()+data.geom_xpos[g,2]
                                for g,v in meshes.items()])
                return np.r_[base,np.minimum(0.,1000*floor-plan['target_mm'])/plan['scale_mm']]
            return solve(residual,x0,**kwargs)
        with patch.object(live.finish,'least_squares',wrap):
            yield


def solve(job):
    case,kind=job
    role,w=case
    stem=role+'-'+str(w)
    folder=source/role/'pivot-journal'
    model=mujoco.MjModel.from_binary_path(str(folder/'native-planner.mjb'))
    prior=next(x for x in json.loads((folder/'measured-selection.json').read_bytes()) if x['world']==w)
    change=kind=='reserve' and prior['status']=='path-check-incomplete'
    with np.load(folder/'measured-entry.npz') as z:
        i=np.flatnonzero(z['worlds']==w).item()
        args=z['qpos'][i],z['loads'][i],int(z['mode'][i])
    state={}
    def capture(model,data,neck,addr,names,head_floor=None):
        tail,rows=rear.plan(model,data,neck,addr,names,head_floor=head_floor)
        state.update(tail=tail,addr=addr,rows=rows)
        return tail,rows
    with patch.object(live,'limit_trunk_angle',sole_reserve if change else normal_limit),patch.object(live,'plan_rearward',capture):
        path,report=live.plan(model,cfg,*args)
    assert len(state['rows'])==report['tail_controls']
    if path is not None:
        np.testing.assert_allclose(path[0],args[0],atol=1e-7,rtol=0)
    with np.load(out/(stem+'.npz')) as z:
        if not change:
            np.testing.assert_array_equal(state['tail'],z['tail'])
            for k,v in report.items():assert prior[k]==v,(stem,k,prior[k],v)
        addr=z['addr']
        delta=float(np.max(abs(state['tail'][0,addr]-z['tail'][0,addr])))
    data=mujoco.MjData(model)
    rows=[]
    for q,r in zip(state['tail'],state['rows']):
        load=rear.balance(model,data,q,.8)
        assert r['static_ok']==load['feasible']
        rows.append(dict(role=role,world=w,group=kind,**r,**load))
    name=stem+'-'+kind
    with (out/(name+'.csv')).open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/(name+'.npz'),tail=state['tail'],path=path if path is not None else np.empty((0,model.nq)))
    receipt=dict(role=role,world=w,group=kind,changed=int(change),joint_delta_rad=delta,**report)
    (out/(name+'.json')).write_text(json.dumps(receipt,indent=2))
    print(name,report['status'],report['static_and_supported_tail'],report['tail_controls'],'delta rad',delta,flush=True)


if __name__=='__main__':
    for f,digest in {**spec['source'],**plan['source']}.items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest,f
    jobs=[(case,kind) for case in spec['cases'] for kind in ('repeat','reserve')]
    with ProcessPoolExecutor(7,mp_context=get_context('fork')) as pool:
        list(pool.map(solve,jobs))
