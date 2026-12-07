"""Restore Adam moments for the seven distinct learned route checkpoints without taking a learning step."""
from pathlib import Path
import argparse
import hashlib
import json
import torch


def network_parameters(saved,network,include_std=False):
    values=saved[network+"_state_dict"]
    prefix="mlp" if "mlp.0.weight" in values else "network"
    keys=[f"{prefix}.{layer}.{suffix}" for layer in (0,2,4,6) for suffix in ("weight","bias")]
    if include_std:
        keys.insert(0,"distribution.std_param")
    return [(network+"."+key,torch.nn.Parameter(values[key].clone())) for key in keys]


def check_adam(saved,parameters,initial=None):
    assert len(saved["param_groups"])==1
    group=saved["param_groups"][0]
    assert len(group["params"])==len(parameters)
    opt=torch.optim.Adam([p for _,p in parameters],lr=group["lr"])
    opt.load_state_dict(saved)
    rows=[]
    for (name,param),key in zip(parameters,group["params"],strict=True):
        if key not in saved["state"]:
            # Some supine actors trained only their output layer. Compare against their real initialization.
            assert param not in opt.state and initial is not None
            network,field=name.split(".",1)
            assert hashlib.sha256(param.detach().numpy().tobytes()).hexdigest()==initial[field]
            rows.append(dict(parameter=name,shape=list(param.shape),adam_step=None,unchanged_since_initialization=True))
            continue
        original=saved["state"][key];restored=opt.state[param]
        for field in ("exp_avg","exp_avg_sq"):
            value=restored[field]
            assert value.shape==param.shape and torch.isfinite(value).all()
            assert torch.equal(value,original[field])
        assert torch.all(restored["exp_avg_sq"]>=0)
        assert restored["step"].item()==original["step"].item() and restored["step"].item()>0
        rows.append(dict(parameter=name,shape=list(param.shape),adam_step=int(restored["step"].item())))
    return rows


def main(record_initial=False):
    folder=Path("records/reports/delivery-file-check")
    models=json.loads((folder/"low-friction-slot-check.json").read_bytes())["models"]
    receipt=folder/"route-initial-layer-hashes.json"
    origins={} if record_initial else json.loads(receipt.read_bytes())
    checked={}
    for slot,m in models.items():
        if "checkpoint" not in m:
            continue
        digest=m["checkpoint_sha256"]
        if digest in checked:
            checked[digest]["slots"].append(slot)
            continue
        file=Path(m["checkpoint"])
        assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
        s=torch.load(file,map_location="cpu",weights_only=False)
        if "optimizer_state_dict" in s:
            params=network_parameters(s,"actor",include_std=True)+network_parameters(s,"critic")
            groups={"joint":check_adam(s["optimizer_state_dict"],params)}
            iteration=int(s["iter"])
        else:
            partial=any(len(s[n+"_optimizer_state_dict"]["state"])<len(s[n+"_optimizer_state_dict"]["param_groups"][0]["params"]) for n in ("actor","critic"))
            initial=None
            if partial:
                init_path=file.with_name("model-init.pt")
                if record_initial or init_path.exists():
                    data=torch.load(init_path,map_location="cpu",weights_only=False)["actor_state_dict"]
                    audit=dict(file=init_path.as_posix(),sha256=hashlib.sha256(init_path.read_bytes()).hexdigest(),
                               tensors={k:hashlib.sha256(t.numpy().tobytes()).hexdigest() for k,t in data.items() if k.startswith("mlp.")})
                    if record_initial:
                        origins[digest]=audit
                    else:
                        assert audit==origins[digest]
                initial=origins[digest]["tensors"]
            groups={n:check_adam(s[n+"_optimizer_state_dict"],network_parameters(s,n),initial) for n in ("actor","critic")}
            iteration=int(s["completed_updates"])
        checked[digest]=dict(slots=[slot],checkpoint=m["checkpoint"],saved_iteration=iteration,groups=groups,
                             has_saved_cpu_rng="cpu_rng" in s,has_saved_cuda_rng="cuda_rng" in s)
    assert len(checked)==7
    if record_initial:
        receipt.write_text(json.dumps(origins,indent=2))
    (folder/"route-optimizer-restore.json").write_text(json.dumps(dict(checkpoints=checked,learning_updates=0),indent=2))
    print(len(checked),"distinct checkpoints;",sum(v["adam_step"] is not None for s in checked.values() for g in s["groups"].values() for v in g),"parameter states restored")


if __name__=="__main__":
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--record-initial",action="store_true")
    main(parser.parse_args().record_initial)
