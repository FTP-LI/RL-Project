"""Verify the saved control-375 snapshot without starting a new simulation."""
import gzip
import io
import json
from pathlib import Path

import torch
from getup_disk_fork import checksum
from getup_release_fork_state import digest, signature


def main():
    root = Path(__file__).resolve().parents[2]
    run = json.loads((root / "project.json").read_bytes())["goal_execution"]["getup_rearward_reserve"]
    collection = root / run["collection"]
    assert checksum(collection) == run["collection_sha256"]
    ledger = json.loads(collection.read_bytes())
    info = ledger["checkpoint_375"]
    directory = Path.home() / "XGO-Duck/getup-disk-fork"
    archive = directory / info["physical"]
    aux = directory / info["auxiliary"]
    assert checksum(archive) == info["physical_sha256"] and checksum(aux) == info["auxiliary_sha256"]
    with gzip.open(archive, "rb") as stream:
        saved = torch.load(io.BytesIO(stream.read()), map_location="cpu", weights_only=False)
    physical = {name: signature(value) for name, value in zip(saved["labels"], saved["values"], strict=True)}
    physical["rng"] = signature(saved["rng"])
    assert physical == saved["physical"]
    controller_hash = digest(signature(saved["controller"]))
    assert controller_hash == saved["controller_hash"]
    for live in ledger["late_fork"].values():
        assert live["physical"]["state_sha256"] == digest(physical)
        assert live["physical"]["counters"] == [375, 1875]
        assert live["controller_sha256"] == controller_hash
    aux_state = torch.load(aux, map_location="cpu", weights_only=False)
    assert set(aux_state) == set(info["pivot_fields"])
    record = dict(physical_fields=len(physical), controls=375, physics_steps=1875,
                  roles=list(ledger["late_fork"]), archive=info, state_sha256=digest(physical),
                  controller_sha256=controller_hash, auxiliary_state_sha256=digest(signature(aux_state)))
    target = root / "records/reports/getup-rearward-reserve/checkpoint-verification.json"
    target.write_text(json.dumps(record, indent=2) + "\n")
    print("verified", target, flush=True)


if __name__ == "__main__":
    main()
