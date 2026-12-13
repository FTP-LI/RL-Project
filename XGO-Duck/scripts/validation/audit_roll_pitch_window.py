"""Verify entry, point loads and population counts. Incomplete arms never enter denominators."""
from probe_roll_boundary_77 import *
import sys,probe_roll_boundary_77 as core
from pathlib import Path
STAGE="roll-pitch-window"
CFG=ROOT/"configs/experiments/roll_pitch_window.json"
RAW=ROOT/"records/evaluations"/STAGE
OUT=ROOT/"records/reports"/STAGE
core.RAW=RAW
core.CFG=CFG
def audit(role,orig=False):
    out=OUT if role=="selected-first" else OUT/role
    out.mkdir(exist_ok=True)
    cfg=read(CFG);rule=read(CFG.with_name('roll_pitch_window_candidate.json'))
    assert digest(CFG)==rule['source'] and digest(Path(__file__).with_name('run_roll_pitch_window.py'))==cfg["code"]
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
        with np.load(p/'support.npz') as z:
            np.testing.assert_array_equal(z['ms'],v['ms'][400:940])
            np.testing.assert_allclose(z['force'][:,cfg['sites']],v['load'][400:940],rtol=1e-6)
            f=z['force'][60:220,:,1]
            assert np.isfinite(f).all()
        if name.startswith('candidate'):
            with np.load(p/'pitch.npz') as z:
                np.testing.assert_array_equal(z['k'],np.arange(628,632))
                np.testing.assert_allclose(z['actual']-z['before'],z['mask']*.02,atol=2e-7)
                np.testing.assert_array_equal(z['actual'],t['actual'][28:32,:,6])
                print("DELIVERED",name,z['mask'].sum(1))
        else:assert digest(p/'support.npz')==rule['evidence'][name] or role!='selected-first'
        weak=(f<=.01).sum(0)
        run=np.zeros(896,int);longest=run.copy()
        for ms in f:
            run=(run+1)*(ms<=.01)
            longest=np.maximum(longest,run)
        vel=t['qvel'][31,:,12];lost=(~t['ground_contact'][23:31]).sum(0)
        low,high=np.percentile(vel[enter],[25,75])
        for label,mask in [('all',enter),('fast',enter&(vel<low)),('slow',enter&(vel>high))]:
            support.append(dict(arm=name,subset=label,n=int(mask.sum()),target632=t["actual"][31,mask,6].mean(),speed632=vel[mask].mean(),weak_ms=weak[mask].mean(),longest_ms=longest[mask].mean(),mean_bw=f[:,mask].mean(),lost=lost[mask].sum(),corr=np.corrcoef(lost[mask],weak[mask])[0,1]))
        for w in np.flatnonzero(enter):
            detail.append(dict(arm=name,world=w,speed632=vel[w],weak_ms=weak[w],longest_ms=longest[w],mean_bw=f[:,w].mean(),lost=lost[w]))
        for group,ids in grp.items():
            for w in ids:
                peak=t['weighted'][:70,w].max()
                pop.append(dict(arm=name,group=group,world=w,entered=int(enter[w]),peak=peak,ready=None if partial else int(keep[w]),lost=" ".join(str(i+601) for i in np.flatnonzero(~t['ground_contact'][:46,w]) if i>=23)))
        for j,w in enumerate(cfg['sites']):
            poses[name+'_'+str(w)]=t['qpos'][:,w]
            for i,ms in enumerate(v['ms']):
                loads.append(dict(arm=name,world=w,ms=ms,dt=t["dt"][i],body=v["load"][i,j,0],head=v["load"][i,j,1],left=v["load"][i,j,2],right=v["load"][i,j,3]))
            for i in range(min(100,len(t['k']))):
                k=601+i
                take=(v['ms']>i*20)&(v['ms']<=i*20+20)
                assert t['dt'][take].sum()==20
                np.testing.assert_array_equal(v['qvel'][take,j][-1],t['qvel'][i,w])
                mean=np.average(v['load'][take,j],axis=0,weights=t['dt'][take])
                sites.append(dict(arm=name,world=w,k=k,head_bw=mean[1],left_bw=mean[2],right_bw=mean[3],
                    height_mm=t['head_z'][i,w]*1000,omega=np.linalg.norm(t["angular_velocity"][i,w]),pitch=t["angular_velocity"][i,w,1],
                    angle=t['angle'][i,w] if np.isfinite(t['angle'][i,w]) else None,weighted=t['weighted'][i,w] if np.isfinite(t['weighted'][i,w]) else None,
                    ground=int(t['ground_contact'][i,w]),head=int(t['head_contact'][i,w]),left=int(t['foot_contact'][i,w,0]),right=int(t['foot_contact'][i,w,1])))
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
    for f,rows in [('support',support),('detail',detail),('summary',stats),('worlds',pop),('controls',sites),('boundary',early),('loads',loads)]:table(out/(f+'.csv'),rows)
    np.savez_compressed(out/'poses.npz',**poses)
    print(metrics,gu,"Gate",ok)
if __name__=='__main__':
    from pathlib import Path
    audit(sys.argv[1],"--original" in sys.argv)
