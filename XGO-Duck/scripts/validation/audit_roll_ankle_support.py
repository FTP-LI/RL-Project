"""Use the frozen unsorted control pair. Count contact shifts across steps, not just at 642."""
import csv,sys,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(p,rows):
    with p.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n");w.writeheader();w.writerows(rows)
def audit(role):
    stage='roll-ankle-support'
    raw=ROOT/"records/evaluations"
    report=ROOT/"records/reports"
    out=report/stage
    if role!='selected-first':out=out/role
    out.mkdir(exist_ok=True,parents=True)
    spec=ROOT/"configs/experiments/roll_ankle_support.json"
    cfg=read(spec)
    assert sha(spec)==read(ROOT/'project.json')['goal_execution']['roll_ankle_support']['protocol_sha256']
    assert sha(Path(__file__).with_name("run_roll_ankle_support.py"))==cfg['code']
    hist=report/cfg['controls_first']/'decision.json'
    assert sha(hist)==cfg['prior']
    plan=read(ROOT/"configs/experiments/walk_speed_route.json")
    groups=plan["seven_command"]["groups"]
    src=ROOT/plan["record"]/role
    ref=sha(src/"roll-entry-state.pt");assert ref==cfg["snapshots"]["walk_speed_route/"+role]
    with np.load(src/"trace-0501-0600.npz") as z:entered=(z["mode"][-1]==1)&(z["roll_phase"][-1]==1)
    starts={};proof={};ready={};stats=[];pop=[];guards=[];summary=[];cases=[];poses={}
    for name in ['original-a','original-b','candidate-a','candidate-b']:
        control=name.startswith("original")
        prior=control and role=='selected-first'
        p=raw/(cfg["controls_first"] if prior else stage)/name/role/"entry"
        if guards and not p.exists():break
        assert read(p/'start.json')['source']==ref
        for file in ['restored.npz','start.npz']:
            with np.load(p/file) as z:
                for k,v in z.items():np.testing.assert_array_equal(v,starts.setdefault((file,k),v))
        proof[name]={q.name:sha(q) for q in p.glob('*') if q.is_file()}
        if prior:assert proof[name]==read(hist)['proof'][name]
        partial=(p/"stop.json").exists()
        if partial:
            guard=next((p/"protected").glob("*.npz"))
            with np.load(guard) as z:
                for j,w in enumerate(z['world']):guards.append(dict(arm=name,world=int(w),k=int(z["control"]),depth_mm=float(z["head_penetration_m"][j]*1000)))
            (out/'guard.npz').write_bytes(guard.read_bytes())
        else:
            for f,h in read(p/'proof.json').items():assert proof[name][f]==h
            rec=read(p/"entry-file.json")
            assert rec["source"]==ref and rec["sha256"]==proof[name]["command-entry.pt"]
            with np.load(p/"boundary.npz") as z:keep=z['ready']
            with np.load(p/"landing.npz") as z:land=z["landed"]
            assert (keep<=land).all() and (land<=entered).all()
            ready[name]=keep
            assert rec["admission"]=={k:int(keep[ids].sum()) for k,ids in groups.items()}
            stats.append(dict(arm=name,entered=int(entered.sum()),landed=int(land.sum()),ready=int(keep.sum()),**rec["admission"]))
        t=dict(np.load(p/'window.npz'))
        actual=t['actual'][39][:,[4,13]]
        if control:
            before=actual;delta=np.zeros(len(actual))
        else:
            a=dict(np.load(p/"ankle.npz"));before=a['prior'];delta=a['delta']
            np.testing.assert_array_equal(actual,a['actual'])
            np.testing.assert_allclose(actual,before+np.column_stack([delta,-delta]),atol=1e-6)
            np.testing.assert_allclose(delta,np.where(a["roll"],np.clip(.70-(before[:,0]-before[:,1])/2,0,.12),0),atol=1e-6)
        pair=(before[:,0]-before[:,1])/2
        miss=~t["ground_contact"]
        for mask,label in [(entered,"all"),(entered&(pair<.70),"below")]:
            summary.append(dict(arm=name,subset=label,count=int(mask.sum()),changed=int((delta[mask]>0).sum()),median=np.median(pair[mask]),target640=((actual[:,0]-actual[:,1])/2)[mask].mean(),joint641=((t['qpos'][40,:,11]-t['qpos'][40,:,20])/2)[mask].mean(),lost642=miss[41,mask].sum(),lost643=miss[42,mask].sum(),lost642_646=miss[41:46,mask].sum(),lost624_646=miss[23:46,mask].sum(),ready=None if partial else keep[mask].sum()))
        for w in cfg['sites']:
            poses[name+'_'+str(w)]=t["qpos"][:,w]
        for group,ids in groups.items():
            for w in ids:
                pop.append(dict(arm=name,group=group,world=w,entered=int(entered[w]),prior=pair[w],delta=delta[w],joint641=(t['qpos'][40,w,11]-t['qpos'][40,w,20])/2,lost=" ".join(str(k+601) for k in np.flatnonzero(miss[23:46,w])+23),peak=t['weighted'][:70,w].max(),ready=None if partial else int(keep[w])))
    metrics={}
    for key in ['original','candidate']:
        names=[key+'-'+tag for tag in 'ab']
        if not all(n in ready for n in names):continue
        a,b=[ready[n] for n in names]
        metrics[key]=dict(total=int(a.sum()+b.sum()),different=int((a^b).sum()),both=int((a&b).sum()),minimum=min(min(z[k] for k in groups) for z in stats if z['arm'] in names))
    ok=False
    if not guards and 'candidate' in metrics:
        x,y=metrics['original'],metrics['candidate']
        ok=y["total"]>=max(1755,x['total']) and y["different"]<=min(25,x['different']) and y["minimum"]>=122 and all(z['landed']>=812 for z in stats if z["arm"].startswith('candidate'))
    for label,data in [('summary',stats),('worlds',pop),('contacts',summary)]:table(out/(label+'.csv'),data)
    decision=dict(source=ref,role=role,metrics=metrics,guards=guards,passed=ok,proof=proof,hardware_io=False,learning_updates=0)
    (out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n',encoding='utf8')
    print(metrics,guards,"Gate",ok)
if __name__=='__main__':audit(sys.argv[1])
