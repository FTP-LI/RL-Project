"""Archive or restore the six small simulation entries after checking their published receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT/"records/reports/getup-stand-history-training"
SOURCE = ROOT/"records/reports/getup-native-stand-transfer"
CASES = ((1262,47),(1263,174),(1262,133),(1263,406),(1262,109),(1263,121))


def contents():
    result = {}
    for seed, world in CASES:
        note = json.loads((SOURCE/f"seed-{seed}-world-{world}"/"receipt.json").read_bytes())["entry"]
        b = note["binding"]
        assert (b["seed"], b["world"]) == (seed, world)
        folder = f"{seed}-{world}-{b['source'][:10]}-{b['protocol'][:10]}"
        result[folder] = note
    return result


def verify(data, note, receipt):
    if json.loads(receipt) != note or hashlib.sha256(data).hexdigest() != note["sha256"]:
        raise ValueError("native entry differs from its published receipt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pack","restore","verify"))
    parser.add_argument("--directory", type=Path, default=Path.home()/"XGO-Duck/front-edge-native-entries")
    args = parser.parse_args()
    bundle = REPORT/"native-standing-entries.zip"
    entries = contents()
    if args.mode == "pack":
        with tempfile.TemporaryDirectory(dir=REPORT) as tmp:
            out = Path(tmp)/bundle.name
            with zipfile.ZipFile(out,"w") as z:
                for folder,note in entries.items():
                    files = [(args.directory/folder/name).read_bytes() for name in ("entry.pt.gz","entry.json")]
                    verify(files[0],note,files[1])
                    for name,data in zip(("entry.pt.gz","entry.json"),files):
                        z.writestr(folder+"/"+name,data)
            out.replace(bundle)
    with zipfile.ZipFile(bundle) as z:
        files = {}
        for folder,note in entries.items():
            data = z.read(folder+"/entry.pt.gz")
            receipt = z.read(folder+"/entry.json")
            verify(data,note,receipt)
            files[folder+"/entry.pt.gz"] = data
            files[folder+"/entry.json"] = receipt
        assert sorted(files) == sorted(z.namelist())
    if args.mode == "restore":
        # Check every destination before writing. Keep a different user's cached release intact.
        for name,data in files.items():
            dest = args.directory/name
            if dest.exists() and dest.read_bytes() != data:
                raise FileExistsError(f"Existing entry differs: {dest}")
        for name,data in files.items():
            dest = args.directory/name
            dest.parent.mkdir(exist_ok=True,parents=True)
            if not dest.exists():
                with dest.open("xb") as stream:
                    stream.write(data)
            assert dest.read_bytes() == data
    print(args.mode, len(entries), "entries verified,", bundle.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
