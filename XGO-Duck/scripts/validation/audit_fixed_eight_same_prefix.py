"""Reconcile same-prefix fixed-eight score gains with the corresponding actuator verdicts."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[2]


def main():
    reports=ROOT/"records/reports"
    anchor=json.loads((reports/"getup-blend-end-tilt/decision.json").read_bytes())
    digest=anchor["archived_prefix"]["sha256"]
    actual=ROOT/anchor["archived_prefix"]["collection"]
    assert hashlib.sha256(actual.read_bytes()).hexdigest()==digest
    records=[]
    for path in sorted(reports.glob("getup-*/decision.json")):
        d=json.loads(path.read_bytes())
        if d.get("archived_prefix")!=anchor["archived_prefix"]:continue
        roles=d["role_order"];assert len(roles)==4
        sets=[set(d["roles"][r]["fixed"]) for r in roles]
        common=sets[-1]-set.union(*sets[:-1])
        assert common==set(d["new_over_accepted_and_both"])
        verdict=path.with_name("target-verdict.json")
        if verdict.exists():
            v=json.loads(verdict.read_bytes())
            proof=set(v["verified_fixed_gains"] if "verified_fixed_gains" in v else v["verified_common_fixed_gains"])
            assert proof<=common
            if "changed_worlds" in v:assert proof<=set(v["changed_worlds"])
            eligible=len(proof)>=2 and d["both_pose_coverage"] and d["maintained_both_repeats"]
            assert eligible==v["eligible"]
        else:
            assert not common
            proof=set();eligible=False
        records.append(dict(experiment=path.parent.name,candidate=roles[-1],candidate_fixed=len(sets[-1]),raw_common=" ".join(map(str,sorted(common))),
            verified_common=" ".join(map(str,sorted(proof))),verified_common_count=len(proof),pose_coverage=d["both_pose_coverage"],
            pose_counts_maintained=d["maintained_both_repeats"],eligible=eligible,decision_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            target_verdict_sha256=hashlib.sha256(verdict.read_bytes()).hexdigest() if verdict.exists() else ""))
    path=reports/"full-motion-training-plan/fixed-eight-same-prefix.csv"
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    print(len(records),[(r["experiment"],r["verified_common"]) for r in records if r["verified_common"]],sum(int(r["eligible"]) for r in records))


if __name__=="__main__":main()
