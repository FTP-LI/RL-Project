"""Verify entry, point loads and population counts. Incomplete arms never enter denominators."""
from probe_roll_boundary_77 import *
import sys,probe_roll_boundary_77 as core
from pathlib import Path
STAGE="roll-stance-amplitude"
CFG=ROOT/"configs/experiments/roll_stance_amplitude.json"
RAW=ROOT/"records/evaluations"/STAGE
OUT=ROOT/"records/reports"/STAGE
core.RAW=RAW
core.CFG=CFG
def audit(role,orig=False):
    out=OUT if role=="selected-first" else OUT/role
    out.mkdir(exist_ok=True)
    cfg=read(CFG);rule=read(CFG.with_name('roll_stance_amplitude_candidate.json'))
    assert digest(CFG)==rule['source'] and digest(Path(__file__).with_name('run_roll_stance_amplitude.py'))==cfg["code"]
    plan=read(ROOT/"configs/experiments/walk_speed_route.json")
    grp=plan['seven_command']['groups']
    src=ROOT/plan['record']/role
    sha=digest(src/"roll-entry-state.pt");assert sha==cfg['snapshots']['walk_speed_route/'+role]
    with np.load(src/'trace-0501-0600.npz') as t:
        enter=(t["mode"][-1]==1)&(t["roll_phase"][-1]==1)
    stats=[];sites=[];pop=[];gu=[];poses={};proof={};ready={};early=[];loads=[];starts={}
    support=[];detail=[]
    names=rule["control_pair"]+([] if orig else rule["arms"])
    for name in names:
        p=(RAW.parent/'roll-head-load' if name.startswith('original') else RAW)/name/role/"entry"
        if not p.exists() and gu:break
        if name.startswith("original"):
            prior=OUT.parent/'roll-head-load'
            if role!="selected-first":prior=prior/role
            assert digest(prior/'decision.json')==cfg['controls'][role]
            assert read(prior/'decision.json')['proof'][name]=={q.name:digest(q) for q in p.glob('*') if q.is_file()}
        assert read(p/'start.json')['source']==sha
        for file in ['restored.npz','start.npz']:
            before=dict(np.load(p/file))
            for k,v in before.items():np.testing.assert_array_equal(v,starts.setdefault((file,k),v))
        proof[name]={q.name:digest(q) for q in p.glob('*') if q.is_file()}
        partial=(p/'stop.json').exists()
        if partial:
            guard=next((p/"protected").glob("*.npz"))
            with np.load(guard) as z:
                for j,w in enumerate(z['world']):
                    gu.append(dict(arm=name,world=int(w),k=int(z["control"]),depth_mm=float(z["head_penetration_m"][j]*1000)))
            (out/'guard.npz').write_bytes(guard.read_bytes())
            stats.append(dict(arm=name,entered=int(enter.sum()),landed=None,ready=None,eligible=None,**dict.fromkeys(grp)))
        else:
            for f,h in read(p/'proof.json').items():assert proof[name][f]==h
            rec=read(p/'entry-file.json')
            assert rec['source']==sha and rec['sha256']==proof[name]['command-entry.pt']
            with np.load(p/'boundary.npz') as z:
                keep=z['ready'];el=z['eligible']
            with np.load(p/'landing.npz') as z:land=z['landed']
            assert (el<=keep).all() and (keep<=land).all() and (land<=enter).all()
            ready[name]=keep
            assert rec["admission"]=={k:int(keep[ids].sum()) for k,ids in grp.items()}
            stats.append(dict(arm=name,entered=int(enter.sum()),landed=int(land.sum()),ready=int(keep.sum()),eligible=int(el.sum()),**rec['admission']))
        print(stats[-1])
        t=dict(np.load(p/'window.npz'));v=dict(np.load(p/'solver.npz'))
        assert np.array_equal(t['ms'],v['ms']) and np.all(np.diff(v['ms'])==t['dt'][1:])
        assert np.isfinite(v['load']).all() and (v['load']>=0).all()
        w0,x0,y0,z0=t['qpos'][49:59,:,3:7].transpose(2,0,1)
        match=t['foot_contact'][49:59].all(2)&(1-2*(x0*x0+y0*y0)>=np.cos(np.deg2rad(15)))&(t['angular_velocity'][49:59,:,1]>0)
        can=enter&match.any(0)
        onset=np.where(can,650+match.argmax(0),-1)
        affected=np.zeros_like(enter)
        if name.startswith("candidate"):
            with np.load(p/'hip.npz') as z:
                np.testing.assert_array_equal(z['k'],np.arange(rule['first'],rule['stop']))
                np.testing.assert_allclose(z['actual']-z['before'],z['mask'][:,:,None]*np.array([-1.,1.])*np.where(onset[None,:,None]==rule["first"],rule["offset_rad"],rule["late_offset_rad"]),atol=2e-7)
                np.testing.assert_array_equal(z['actual'],t['actual'][rule['first']-600:rule['stop']-600][:,:,[2,11]])
                np.testing.assert_array_equal(z['onset'],onset)
                d=z['k'][:,None]-onset
                np.testing.assert_array_equal(z['mask'],(d>=0)&(d<5))
                affected=z['mask'].any(0)
                np.testing.assert_array_equal(affected,can)
                print('HIP',name,z['mask'].sum(1))
        for label,mask in [('all',enter),('contact',can),('other',enter&~can)]:
            if not mask.any():continue
            def hip(u,idx):return (u[54,mask,idx]-u[54,mask,idx+9]).mean()/2
            support.append(dict(arm=name,subset=label,n=int(mask.sum()),changed=int((mask&affected).sum()),target655=hip(t['actual'],2),angle655=hip(t['qpos'],9),
                pitch655=t['angular_velocity'][54,mask,1].mean(),peak_geo=t['angle'][49:70,mask].max(0).mean(),
                peak_eff=t['weighted'][49:70,mask].max(0).mean(),lost=(~t['ground_contact'][50:70,mask]).sum(),admitted=None if partial else keep[mask].sum()))
        for w in np.flatnonzero(enter):
            detail.append(dict(arm=name,world=w,gate=int(can[w]),onset=int(onset[w]),changed=int(affected[w]),angle650=t['angle'][49,w],
                effective650=t['weighted'][49,w],geometric_peak=t['angle'][49:70,w].max(),supported_peak=t['weighted'][49:70,w].max(),
                hip655=(t['qpos'][54,w,9]-t['qpos'][54,w,18])/2,ground_loss=(~t['ground_contact'][50:70,w]).sum(),both=int(t['foot_contact'][50:70,w].all(1).sum())))
        for w in [206,236,196]:
            poses[name+'_'+str(w)]=t['qpos'][:,w]
            for i in range(23,min(100,len(t['k']))):
                sites.append(dict(arm=name,world=w,k=601+i,ground=int(t['ground_contact'][i,w]),head=int(t['head_contact'][i,w]),
                    left=int(t['foot_contact'][i,w,0]),right=int(t['foot_contact'][i,w,1]),pitch=t['angular_velocity'][i,w,1],
                    angle=t['angle'][i,w],weighted=t['weighted'][i,w],hip=(t['qpos'][i,w,9]-t['qpos'][i,w,18])/2))
        for group,ids in grp.items():
            for w in ids:
                peak=t['weighted'][:70,w].max()
                pop.append(dict(arm=name,group=group,world=w,entered=int(enter[w]),peak=peak,ready=None if partial else int(keep[w]),lost=" ".join(str(i+601) for i in np.flatnonzero(~t['ground_contact'][:46,w]) if i>=23)))
    metrics={}
    for key,arms in [('original',rule['control_pair']),('candidate',rule['arms'])]:
        core.RAW=RAW.parent/'roll-head-load' if key=='original' else RAW
        if all((core.RAW/n/role/"entry/boundary-read.npz").exists() and n in proof for n in arms):
            early.extend(pair(key,arms,role))
        if all(n in ready for n in arms):
            a,b=[ready[n] for n in arms]
            metrics[key]=dict(total=int(a.sum()+b.sum()),different=int((a^b).sum()),both=int((a&b).sum()),minimum=min(min(z[k] for k in grp) for z in stats if z['arm'] in arms))
    ok=None
    if not orig:
        ok=not gu and 'candidate' in metrics and 'original' in metrics
        if ok:
            x,y=metrics['original'],metrics['candidate']
            ok=y['total']>=max(rule['required_total'],x['total']) and y['different']<=min(rule['max_switches'],x['different']) and y['minimum']>=rule['minimum_group'] and all(z["landed"]>=812 for z in stats if z["arm"] in rule["arms"])
    dump(out/('reference.json' if orig else 'decision.json'),dict(source=sha,role=role,metrics=metrics,guards=gu,passed=ok,proof=proof,hardware_io=False,learning_updates=0))
    for f,rows in [('support',support),('detail',detail),('summary',stats),('worlds',pop),('controls',sites),('boundary',early)]:table(out/(f+'.csv'),rows)
    np.savez_compressed(out/'poses.npz',**poses)
    print(metrics,gu,"Gate",ok)
if __name__=='__main__':
    from pathlib import Path
    audit(sys.argv[1],"--original" in sys.argv)
