"""Audit equal restored state, single-input edit, applied targets and physical roll outcomes."""
import csv
import numpy as np
from review_nominal_skill_composition_handoff import replay
from test_roll_entry_gravity import KEY, REPORT, ROLES, dev

def chunks(role,branch):
    return [dict(part,file=role+"/"+part["file"]) for part in branch["chunks"]]

def main():
    node=dev.read(dev.PROJECT)["goal_execution"][KEY]
    src=dev.ROOT/node["collection"];ledger=dev.read(src,node["collection_sha256"]);folder=src.parent
    cfg=dev.read(folder/"protocol.json",ledger["protocol_sha256"])
    assert all(p==ledger["roll_fork"][ROLES[0]] for p in ledger["roll_fork"].values())
    assert not ledger["learning_updates"] and not ledger["reserved_seed_used"] and not ledger["hardware_io"]
    prefix=[p for p in chunks("shared",ledger["prefix"])+chunks(ROLES[0],ledger["branches"][ROLES[0]]) if p["last"]<=600]
    assert prefix[-1]["last"]==600
    refs={};rolls=[];rows=[];details={}
    for role in ROLES:
        b=ledger["branches"][role];tail=[p for p in chunks(role,b) if p["first"]>600]
        _,entered,landed,reason,peak,_=replay(cfg,folder,dict(chunks=prefix+tail))
        done=set(np.flatnonzero(landed));adm=set(b["command_entry_worlds"]);assert adm<=done
        f=folder/role/"gravity-entry.npz";assert dev.sha(f)==b["gravity_entry_sha256"]
        boundary=next(x for x in b["boundaries"] if x["control"]==600);p=folder/role/boundary["file"];assert dev.sha(p)==boundary["sha256"]
        with np.load(f) as g,np.load(p) as packet:
            ids=g["worlds"];x=packet["actor_input"];sent=packet["actual_target"]
            np.testing.assert_array_equal(sent,packet["expected_articulation_target"])
            if role==ROLES[0]:
                refs=dict(ids=ids,history=g["history"],observed=g["observed"],x=x,sent=sent)
            np.testing.assert_array_equal(ids,refs["ids"])
            for key in ("history","observed"):np.testing.assert_array_equal(g[key],refs[key])
            np.testing.assert_array_equal(x[ids,:3],refs["x"][ids,:3])
            np.testing.assert_array_equal(x[ids,6:],refs["x"][ids,6:])
            expected=g["observed"][ids].copy()
            if role==ROLES[-1]:
                valid=g["valid"][ids]
                expected[valid]=(g["history"][:,ids[valid]].sum(0)+expected[valid])/3
            np.testing.assert_allclose(x[ids,3:6],expected,atol=2e-6,rtol=0)
            diff=np.max(np.abs(sent-refs["sent"]),axis=1)
            if role!=ROLES[-1]:assert diff[ids].max()<3e-5
        details[role]=dict(rolls=int(entered.sum()),landed=len(done),admission=b["command_admission"],
            changed_targets=int((diff[ids]>3e-5).sum()),largest_target_change_rad=float(diff[ids].max()))
        rolls.append(done)
        for w in range(len(entered)):
            rows.append(dict(role=role,world=w,roll_entered=int(entered[w]),target_change_rad=diff[w],
                landed=int(w in done),admitted=int(w in adm),outcome=reason[w],peak_supported_deg=peak[1,w]))
    with (REPORT/"world-results.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    a,b,c=rolls;candidate=details[ROLES[-1]];ad=candidate["admission"]
    result=dict(roles=details,new_vs_both=sorted(map(int,c-(a|b))),lost_vs_both=sorted(map(int,(a&b)-c)),
        original_route_reachable=len(c)>=812 and min(ad.values())>=122 and sum(ad.values())>=852,
        collection_sha256=dev.sha(src),protocol_sha256=dev.sha(folder/"protocol.json"),learning_updates=0,
        reserved_seed_used=False)
    dev.write(REPORT/"decision.json",result);print(result,flush=True)
if __name__=="__main__":
    main()
