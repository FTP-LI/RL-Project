"""Align all three movements by the first actual change caused by an earlier path clock."""
import csv
import json
from unittest.mock import patch
import render_getup_early_blend as video
from review_fixed_getup_gate import check

STAGE="getup-second-dwell"
OUT=video.ROOT/"records/reports"/STAGE

def main():
    independent=check(STAGE)
    (OUT/"gate-review.json").write_text(json.dumps(independent,indent=2))
    with (OUT/"dwell-delivery.csv").open() as f:
        rows=list(csv.DictReader(f))
    delivery={}
    for r in rows:
        w=int(r["world"])
        delivery[w]=int(r["first_changed"]) if r["first_changed"] else None
        delivery[w,"ticks"]={delivery[w]}
    with patch.multiple(video,STAGE=STAGE,OUT=OUT,LABELS=["Full wait A","Full wait B","Early exit"]):
        cfg,roles,onset,traces,samples=video.collect(first_plot=317)
        video.draw(roles,samples)
        video.render(cfg,roles,onset,traces,delivery,slow_start=310)

if __name__=="__main__":main()
