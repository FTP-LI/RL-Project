"""Render the same three examples with the separately verified hip-landing and command inputs."""
import render_walk_speed_tracking as renderer
from analyze_walk_speed_tracking import ROOT,digest,read,ROLES

if __name__=="__main__":
    cfg=read(ROOT/"configs/experiments/walk_speed_retest.json")
    renderer.RAW=ROOT/"records/evaluations"/cfg["source"]/cfg["repetition"]
    renderer.OUT=ROOT/"records/reports/walk-speed-retest"
    role=ROLES[1]
    state=read(renderer.OUT/"progress.json")[role]
    for arm in ("original-a","forward-0135","lateral-028"):
        d=renderer.RAW/role/arm
        assert digest(d/"result.json")==state[arm]["sha256"]
        assert read(d/"receipt.json")["snapshot_sha256"]==cfg["snapshots"][role]
    renderer.main()
