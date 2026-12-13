"""Reconstruct the latest roll support losses and pin an archived alternate."""

import json

import numpy as np

from review_nominal_low_friction_roll_support_windows import ROOT, digest, read, support_losses


KEY = "nominal_low_friction_roll_support_recovery"
REPORT = ROOT / "records/reports/nominal-skill-composition/low-friction-roll-support-recovery"
PRIOR = "nominal_low_friction_getup_weight_comparison"
PRIOR_ROLE = "archived-friction-distribution"
TRAINING_EXPORT = ROOT / "records/reports/roll-friction-paired-training/low-friction/export.json"
ROLL_ROUTE_EVIDENCE = ROOT / "records/reports/roll-forward-input-integration/s1247-friction-low-low-friction/trajectory-readback.json"


def main():
    goals = read(ROOT / "project.json")["goal_execution"]
    entry, previous = goals[KEY], goals[PRIOR]
    assert entry["status"] == "reviewing-saved-roll-support"
    admission = read(ROOT / entry["source"], entry["source_sha256"])
    plan, raw = (read(ROOT / previous[key], previous[key + "_sha256"]) for key in ("protocol", "collection"))
    assert (admission["seed"], admission["friction"], admission["roll_supported_gate_deg"]) == (1257, .8, 330)
    design = plan["composition"]
    start, end = (design[key] for key in ("roll_start_control", "roll_deadline_control"))
    folder = ROOT / plan["record"]
    assert admission["source_collection_sha256"] == previous["collection_sha256"]
    groups = admission["groups_by_role"][PRIOR_ROLE]
    cases = [(name, row) for name, group in groups.items() for row in group["lost_scenes"]
             if row["first_miss"] == "insufficient-ground-supported-rotation"]
    worlds = [row["world"] for _, row in cases]
    steps, peak, geometric, supported, airborne, lateral = support_losses(
        (folder / "shared", raw["prefix"]["chunks"]), folder / PRIOR_ROLE, raw["branches"][PRIOR_ROLE],
        start, end, worlds)
    rows = []
    for j, (group, miss) in enumerate(cases):
        stop = int(peak[j])
        angle = float(supported[stop, j])
        np.testing.assert_allclose(angle, miss["highest_supported_angle_deg"], atol=1e-6, rtol=0)
        loss = airborne[:stop + 1, j] + lateral[:stop + 1, j]
        np.testing.assert_allclose(loss.sum(), geometric[stop, j] - angle, atol=1e-6, rtol=0)
        events = [dict(control=k, seconds_since_roll=round((k - start) * .02, 3),
                       no_contact_deg=float(airborne[i, j]), lateral_deg=float(lateral[i, j]))
                  for i, k in enumerate(steps[:stop + 1]) if loss[i] > 1e-7]
        rows.append(dict(scene=miss["world"], command=group, pose=miss["actual_release"],
            supported_deg=angle, geometric_deg=float(geometric[stop, j]), peak_control=steps[stop],
            no_contact_loss_deg=float(airborne[:stop + 1, j].sum()), lateral_loss_deg=float(lateral[:stop + 1, j].sum()),
            largest_event=events[int(np.argmax([e["no_contact_deg"] + e["lateral_deg"] for e in events]))],
            losses=events))

    archived_model = read(TRAINING_EXPORT)
    for field in ("model", "checkpoint"):
        assert digest(ROOT / archived_model[field]) == archived_model[field + "_sha256"]
    assert archived_model["metadata_preserved"] and (archived_model["input_width"], archived_model["output_width"]) == (61, 14)
    comparison = read(ROLL_ROUTE_EVIDENCE)
    result = dict(status="verified-original-support-losses", seed=1257, foot_friction=.8, threshold_deg=330,
        source_admission_sha256=entry["source_sha256"], source_collection_sha256=previous["collection_sha256"],
        source_result_sha256=previous["result_sha256"], scenes=rows,
        archived_roll=dict(export=TRAINING_EXPORT.relative_to(ROOT).as_posix(), export_sha256=digest(TRAINING_EXPORT),
            model=archived_model["model"], model_sha256=archived_model["model_sha256"],
            checkpoint=archived_model["checkpoint"], checkpoint_sha256=archived_model["checkpoint_sha256"],
            route_evidence=ROLL_ROUTE_EVIDENCE.relative_to(ROOT).as_posix(), route_evidence_sha256=digest(ROLL_ROUTE_EVIDENCE),
            evidence_status=comparison.get("status"), use="Candidate in the new matched-getup route."),
        new_physical_steps=0, learning_updates=0, heldout_used=False)
    REPORT.mkdir(exist_ok=True)
    output = REPORT / "saved-roll-support-readback.json"
    assert not output.exists()
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("ROLL_RECOVERY_SOURCE_VERIFIED", digest(output), len(rows), flush=True)
    for row in rows:
        if row["command"] == "strafe-left":
            print(row["scene"], round(row["supported_deg"], 6), row["largest_event"], flush=True)


if __name__ == "__main__":
    main()
