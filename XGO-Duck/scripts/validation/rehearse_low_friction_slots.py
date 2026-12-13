"""Local, offline only. Exercise the official adapter and restore each slot in isolated copies."""
from pathlib import Path
import io,sys,zipfile,hashlib,csv,json,tarfile,tempfile
import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"records/reports/offline-slot-rehearsal"
PACK=ROOT/"artifacts/packages/project"
FULL=ROOT/"artifacts/packages/board/ai-unoq-0.3.6/xgoduck-ai-unoq-full.zip"
def sha(x):return hashlib.sha256(x).hexdigest()
def read(p):return json.loads(p.read_bytes())
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def pack(p,entries):
    with io.BytesIO() as b:
        with zipfile.ZipFile(b,"w") as z:
            for k,v in sorted(entries.items()):z.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED)
        payload=b.getvalue()
    if p.exists():assert p.read_bytes()==payload,"keep existing package"
    else:p.write_bytes(payload)
    with zipfile.ZipFile(p) as z:
        assert sorted(z.namelist())==sorted(entries)
        for k,v in entries.items():assert z.read(k)==v
    return dict(name=p.name,sha256=digest(p),size=p.stat().st_size,entries={k:sha(v) for k,v in entries.items()})
def main(tmp):
    assert __debug__ and ort.__version__=="1.22.1"
    checksum=digest(FULL)
    assert checksum=="da76986c0de9f1150103ee1e226ac663602c36947431ef22add971462cae99ed"
    with zipfile.ZipFile(FULL) as f:data=f.read("xgoduck-ai-0-3-6-unoq.ard")
    names={x:"xgoduck_"+x+".onnx" for x in ("walk","getup","roulade")}
    with tarfile.open(fileobj=io.BytesIO(data)) as app:
        for name in ["policy.py","rl_core.py",*names.values()]:
            raw=app.extractfile("xgoduck-ai-0-3-6-unoq/src/python/"+name).read()
            (tmp/name).write_bytes(raw)
    sys.path.insert(0,str(tmp))
    import rl_core as core
    from policy import Policy
    assert Path(core.__file__).resolve().parent==tmp.resolve()
    ref=ROOT/"records/reports/standing-onnx-example"
    trace=read(ref/"provenance.json")
    assert digest(ref/"scene428.npz")==trace["example_sha256"]
    with np.load(ref/"scene428.npz") as z:obs=z["observed"];home=z["source_home"]
    assert obs.shape==(25,61)
    mapping=list(csv.DictReader((ROOT/"configs/hardware/policy_joint_mapping.csv").open(encoding="utf-8-sig")))
    assert [int(m["expected_id"]) for m in mapping]==core.POLICY_IDS
    assert [m["joint"] for m in mapping]==trace["joint_names"]
    listing=read(ROOT/"artifacts/delivery/low-friction-simulation.json")
    models=read(ROOT/listing["model_paths_and_checkpoint_hashes"])["models"]
    assert set(models)==set(listing["slot_sha256"].values())
    rollback={n:(tmp/n).read_bytes() for n in names.values()}
    entries={};results=[];transfer=[]
    fixed=ROOT/"records/reports/roll-boundary-77/roll-inputs.npz"
    roll=dict(np.load(fixed))
    assert roll['obs'].shape==(3,70,61)
    parity=[]
    truth=dict(np.load(fixed.with_name("roll-targets.npz")))["targets"]
    def rolling(path,w,variant,unfiltered=False):
        p=Policy();ok,msg=p.load(path,use_model_home=variant);assert ok,msg
        if unfiltered:p.set_action_alphas(leg=0.,head=0.)
        outputs=[]
        for row in roll['obs'][w]:
            q=np.zeros(15,np.float32);dq=q.copy()
            q[core.POLICY_INDEX]=np.rad2deg(row[6:20])
            dq[core.POLICY_INDEX]=np.rad2deg(row[20:34])
            act=p.infer(row[3:6],row[:3],q,dq)
            outputs.append(np.array(p.action_to_deg(act))[core.POLICY_INDEX])
        return np.stack(outputs)
    def replay(path,use_home):
        policy=Policy()
        ok,msg=policy.load(path,use_model_home=use_home);assert ok,msg
        meta=policy.session.get_modelmeta().custom_metadata_map
        assert meta["joint_names"].split(",")==trace["joint_names"]
        assert float(meta["action_scale"])==policy.action_scale==1.
        targets=[]
        for row in obs:
            q=np.zeros(15,np.float32);dq=q.copy()
            q[core.POLICY_INDEX]=np.rad2deg(row[6:20]+home)
            dq[core.POLICY_INDEX]=np.rad2deg(row[20:34])
            act=policy.infer(row[3:6],row[:3],q,dq)
            cmd=np.asarray(policy.action_to_deg(act))
            assert cmd.shape==(15,) and cmd[core.MOUTH_INDEX]==0 and np.isfinite(cmd).all()
            np.testing.assert_allclose(cmd[core.POLICY_INDEX],policy.home_deg+np.rad2deg(act),atol=1e-5)
            targets.append(cmd[core.POLICY_INDEX])
        return policy.home_deg.copy(),np.stack(targets)
    gold={n:replay(tmp/n,False)[1] for n in names.values()}
    for h,m in models.items():
        name=m['slots'][0]
        slot='roulade' if "roll" in name else "getup" if name.startswith("getup") else "walk"
        target=names[slot];path=tmp/target
        blob=(ROOT/m["onnx"]).read_bytes()
        assert sha(blob)==h
        if m.get("checkpoint_path"):assert digest(ROOT/m["checkpoint_path"])==m["checkpoint"]
        entries["models/"+name+".onnx"]=blob
        path.write_bytes(blob)
        assert digest(path)==h
        a,x=replay(path,False);b,y=replay(path,True)
        delta=abs(y-x);i,j=np.unravel_index(delta.argmax(),delta.shape)
        if slot=="roulade":
            for w,world in enumerate([77,196,775]):
                left,right=[rolling(path,w,v) for v in (False,True)]
                assert np.isfinite(left).all() and np.isfinite(right).all()
                if name=="trained-solved-load-roll":
                    raw=rolling(path,w,True,True)
                    plan=read(ROOT/"configs/experiments/walk_speed_route.json")
                    bounds=np.rad2deg(np.array(plan['environment']['joint_limits']))
                    projected=np.clip(raw,bounds[:,0],bounds[:,1])
                    routed=projected.copy()
                    neck=plan["neck_test"]
                    routed[neck["first"]-600:neck["stop"]-600,5]+=np.rad2deg(neck["offset_rad"])
                    for label,out in [("runtime",left),("metadata",right),("raw",raw),("clipped",projected),("neck",routed)]:
                        for step,diff in enumerate(abs(out-np.rad2deg(truth[w]))):
                            parity.append(dict(world=world,control=601+step,home=label,joint=trace["joint_names"][diff.argmax()],max_deg=float(diff.max()),mae_deg=float(diff.mean())))
                for frame_id,difference in enumerate(abs(right-left)):
                    index=difference.argmax()
                    transfer.append(dict(name=name,world=world,state=600+frame_id,joint=trace['joint_names'][index],runtime_deg=float(left[frame_id,index]),metadata_deg=float(right[frame_id,index]),max_diff_deg=float(difference[index])))
        path.write_bytes(rollback[target])
        assert all(digest(tmp/n)==sha(blob0) for n,blob0 in rollback.items())
        np.testing.assert_array_equal(replay(path,False)[1],gold[target])
        results.append(dict(name=name,slot=slot,origin=m["origin"],frames=len(x),home_deg=float(abs(a-b).max()),max_request_deg=float(delta[i,j]),frame=int(i+1),joint=trace['joint_names'][j],rollback=True,sha256=h))
        print(name,slot,round(float(abs(a-b).max()),4),round(float(delta[i,j]),4),"restored")
    PACK.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    entries["PC-ONLY.txt"]=b"Simulation models, not a board image. Use the manifest for controller and routing dependencies.\n"
    entries["manifest.json"]=(ROOT/"artifacts/delivery/low-friction-simulation.json").read_bytes()
    entries["model-review.json"]=(ROOT/listing["model_paths_and_checkpoint_hashes"]).read_bytes()
    entries["policy_joint_mapping.csv"]=(ROOT/"configs/hardware/policy_joint_mapping.csv").read_bytes()
    packages=[pack(PACK/"pc-low-friction-2247.zip",entries),pack(PACK/"factory-policy-slots-d66192d.zip",rollback)]
    with (OUT/"comparison.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n");writer.writeheader();writer.writerows(results)
    with (OUT/"roll.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(transfer[0]),lineterminator="\n");writer.writeheader();writer.writerows(transfer)
    with (OUT/"parity.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(parity[0]),lineterminator="\n");writer.writeheader();writer.writerows(parity)
    info=dict(target_sha256=digest(fixed.with_name("roll-targets.npz")),roll_sha256=digest(fixed),hardware_io=False,algorithm="official Policy.infer, zero movement commands, same physical frames, filtered requests before controller limits",runtime=ort.__version__,source=checksum,scene=trace["example_sha256"],slots=listing["slot_sha256"],servo_ids=core.POLICY_IDS,packages=packages)
    (OUT/"packages.json").write_bytes((json.dumps(info,indent=2)+"\n").encode())
if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir=ROOT/"workspace") as temp:main(Path(temp))
