"""Score the single-output replay at both native entries, verifying all motor targets."""
import json
from unittest.mock import patch

import numpy as np

import score_disk_roll_lateral_median as base

STAGE="roll-entry-head-yaw-only"


def main():
    root=base.ROOT
    plan=base.read(root/"configs/experiments/online_route_with_entry_receipts.json")
    joint=plan["walking"]["joint_names"].index("head_yaw")
    for role in ("selected-first","selected-repeat"):
        for arm in ("original-a","original-b","lateral-median"):
            folder=root/"records/evaluations"/STAGE/role/arm
            proof=base.read(folder/"target-check.json")
            with np.load(folder/"entry.npz") as z:
                delta=z["target"]-z["original"]
                if arm=="lateral-median":
                    # Compare against the original median experiment's actual delivered yaw.
                    previous=root/"records/evaluations/roll-entry-lateral-median"/role/arm/"entry.npz"
                    with np.load(previous) as full:
                        np.testing.assert_array_equal(z["worlds"],full["worlds"])
                        np.testing.assert_allclose(z["target"][:,joint],full["target"][:,joint],rtol=0,atol=3e-5)
            assert abs(np.delete(delta,joint,axis=1)).max()<3e-5
            assert int((abs(delta[:,joint])>3e-5).sum())==proof["changed"]
    with patch.object(base,"STAGE",STAGE):
        base.main()


if __name__=="__main__":
    main()
