"""Save one fresh development entry and repeat the accepted controller from it."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import torch
import capture_online_handoff_snapshot as src
from test_standing_transfer_repeatability import NeckRelease
KEY="rise_route_replay"
STAGE=KEY.replace("_","-")
ROOT=src.route.ROOT
PLAN=ROOT/"configs/experiments"/(KEY+".json")
LOCAL=Path.home()/"XGO-Duck"/STAGE
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        info=src.route.read(src.route.PROJECT)["goal_execution"][KEY]
        config=src.route.read(PLAN,info['protocol_sha256'])
        assert config['entry_capture']['control']==330 and config['environment']['seed']==1257
        assert not LOCAL.exists() and not (ROOT/config['record']).exists()
        # Use the same neck release on first traversal AND after reloading both copies of path memory.
        with patch.object(src.current,"Rise",NeckRelease),patch.multiple(src,KEY=KEY,STAGE=STAGE,LOCAL=LOCAL,
            PLAN=PLAN,REPORT=ROOT/'records/reports'/STAGE):
            src.main()
