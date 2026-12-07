"""Preserve the rejected state while leaving the native roll decision intact."""
from pathlib import Path
import os
import tempfile
import numpy as np
from roll_screen_stop_guard import check_state


def recording_guard(directory):
    directory = Path(directory)

    def observe(state, control, plan):
        decision = check_state(state, control, plan)
        if decision["reason"] == "head-penetration-exceeded":
            depth = np.asarray(state["head_penetration_m"])
            limit = plan["roll"]["criteria"]["head_penetration_max_m"]
            worlds = np.flatnonzero(state["active"] & (depth > limit))
            directory.mkdir(parents=True, exist_ok=True)
            fields = {key: np.asarray(value)[worlds] for key, value in state.items()
                      if np.asarray(value).shape[:1] == depth.shape}
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as handle:
                np.savez_compressed(handle, **fields, world=worlds, control=control, limit_m=limit)
                tmp = handle.name
            os.replace(tmp, directory / f"head-protection-{control}-{Path(tmp).stem}.npz")
        return decision
    return observe


if __name__ == "__main__":
    import argparse
    import runpy
    from unittest.mock import patch
    import nominal_skill_composition_controller as controller
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collector", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    with patch.object(controller, "check_state", recording_guard(args.evidence)):
        runpy.run_path(str(args.collector), run_name="__main__")
