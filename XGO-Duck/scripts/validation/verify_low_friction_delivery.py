"""Read-only check of the published low-friction simulation package. Python standard library."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "records/reports"
FINAL = REPORT / "standing-transfer-independent"
DEV = REPORT / "online-standing-transfer"


def read(path):
    return json.loads(path.read_bytes())


def verify(path, expected):
    data = path.read_bytes()
    if path.suffix in {".json", ".csv", ".py"}:
        data = data.replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def main():
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    manifest = read(ROOT / "artifacts/delivery/low-friction-simulation.json")
    for path, digest in manifest["evidence_sha256"].items():
        verify(ROOT / path, digest)
    roll = REPORT / "roll-midturn-neck-ablation-resume"
    packets = read(roll / "neck-delivery.json")["controls"]
    assert [p["control"] for p in packets] == list(range(627, 632))
    assert all(p["rolling"] == p["different"] == 887 and
               abs(p["mean_difference_rad"] + 0.02) < 1e-6 for p in packets)
    trials = read(roll / "comparison.json")
    assert [trials[k]["admitted"] for k in ("original-a", "original-b", "zero-neck-offset")] == [860, 863, 866]
    admission = trials["zero-neck-offset"]["command_admission"]
    assert {k for k, v in admission.items() if v < 122} == {"backward", "turn-left"}

    dwell = REPORT / "getup-second-dwell"
    gate = read(dwell / "gate-review.json")
    assert gate["eligible"] and gate["coverage"] and gate["maintained"]
    fixed = {role: set(record["fixed"]) for role, record in gate["roles"].items()}
    gains = fixed.pop("second-dwell").difference(*fixed.values())
    assert gains == set(gate["common_gains"]) == {176, 677}
    with (dwell / "dwell-delivery.csv").open(encoding="utf-8-sig") as stream:
        delivered = {int(row["world"]) for row in csv.DictReader(stream)
                     if int(row["skipped_ms"]) == 440 and float(row["delta_rad"]) != 0}
    assert gains <= delivered
    decision = read(REPORT / "getup-second-dwell-training/decision.json")
    assert [r["seed"] for r in decision["results"]] == [6271, 6272, 6273]
    assert not decision["replace"] and not any(r["passed"] for r in decision["results"])

    dev = read(DEV / "repeat-decision.json")
    assert dev["both_passed"] and dev["development_seed"] == 1257 and not dev["reserved_seed_used"]
    for role, total in (("selected-first", 865), ("selected-repeat", 876)):
        run = dev["roles"][role]
        assert run["controls"] == 2125 and run["complete"] == total
        verify(DEV / (role + ".mp4"), run["video"]["sha256"])
    check = read(FINAL / "check.json")
    assert check["seed"] == 2247 and check["passed"] and check["complete"] == 869
    assert check["unchanged_models"] and check["unchanged_controller"]
    assert check["controls"] == 2125 and not check["hardware_io"] and not check["learning_updates"]
    verify(FINAL / "route.mp4", check["sha256"])
    assert read(FINAL / "zero/friction.json")["foot_friction"] == 0.8

    reviewed = read(FINAL / "model-review.json")
    cfg = read(ROOT / manifest["protocol"])
    assert reviewed["routes"] == cfg["seven_command"]["routes"] == manifest["routes"]
    assert reviewed["roll_slot"] == manifest["roll_slot"] == "trained-solved-load-roll"
    assert reviewed["supine_slot"] == manifest["supine_slot"] == "guidance-supine-choice"
    official = trained = 0
    for digest, model in reviewed["models"].items():
        verify(ROOT / model["onnx"], digest)
        assert model["probes"] == 32 and model["joint_order_verified"]
        for slot in model["slots"]:
            assert manifest["slot_sha256"][slot] == digest
        if model["origin"] == "official":
            official += 1
        else:
            assert model["origin"] == "trained" and model["iteration"] > 0
            assert model["optimizers"] and min(model["optimizers"].values()) > 0
            assert model["max_absolute_action_error"] < 1e-5
            verify(ROOT / model["checkpoint_path"], model["checkpoint"])
            trained += 1
    assert (official, trained, len(manifest["slot_sha256"])) == (2, 7, 10)
    print("PASS | fixed gains 176,677 | parent retained | complete 865,876,869 / 896")
    print("PASS | 2 official + 7 trained ONNX | 7 checkpoints | 10 slots")


if __name__ == "__main__":
    main()
