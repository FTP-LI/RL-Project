"""Verify the model files named by both PC-simulation delivery manifests using Python alone."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "artifacts" / "delivery"

def model_records():
    nominal = json.loads((DELIVERY / "nominal-continuous-simulation.json").read_bytes())
    development = json.loads((DELIVERY / "low-friction-development.json").read_bytes())
    for name, record in nominal["official_sources"].items():
        yield "official", name, "onnx", record["archive"]["path"], record["archive"]["sha256"]
    for role, record in nominal["policy_roles"].items():
        for key in ("onnx", "recoverable_checkpoint"):
            file = record.get(key)
            if file:
                yield "nominal", role, key, file["path"], file["sha256"]
    for role, record in development["models"].items():
        yield "development", role, "onnx", record["onnx"], record["sha256"]
        if "checkpoint" in record:
            yield "development", role, "recoverable_checkpoint", record["checkpoint"], record["checkpoint_sha256"]

def main():
    verified = {}
    records = list(model_records())
    for stage, role, kind, path, expected in records:
        if path not in verified:
            digest = hashlib.sha256()
            with (ROOT / path).open("rb") as stream:
                for block in iter(lambda: stream.read(1024*1024), b""):
                    digest.update(block)
            verified[path] = digest.hexdigest()
        if verified[path] != expected:
            raise ValueError(f"SHA-256 mismatch for {stage}/{role}/{kind}: {path}")
    total = sum((ROOT/path).stat().st_size for path in verified)
    print(f"Verified {len(verified)} distinct model and checkpoint paths ({total:,} bytes).")
    for stage in ("official","nominal","development"):
        roles = {role for group,role,*rest in records if group==stage}
        print(f"{stage}: {len(roles)} model entries")
    return verified

if __name__=="__main__":
    main()
