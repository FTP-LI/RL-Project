"""Counter trunk-driven head surface rotation with one bounded head pitch pulse."""
import sys
from datetime import datetime
from unittest.mock import patch
import run_getup_contact_knee as shared
KEY='getup_head_edge'
STAGE='getup-head-edge'
OUT=shared.ROOT/'records/reports'/STAGE
PLAN=shared.ROOT/'configs/experiments'/(KEY+'.json')
def freeze():
    j=shared.read(shared.PROJECT);n=j['goal_execution']['getup_knee_amplitude']
    p=shared.read(shared.ROOT/n['protocol'],n['protocol_sha256']);d=shared.ROOT/p['record']
    run=STAGE+'-'+datetime.now().strftime('%Y%m%dT%H%M%S')
    p['saved_contact_fork']['reference_offset_rad']=.16
    p['late_repeat']=dict(delay_controls=3,extra_pulses=1,joint='head_pitch',offset_rad=-.08)
    p['environment']['run_id']=run;p.update(stage=STAGE,record='records/evaluations/'+run)
    p['left_hip']['offset_rad']=.16
    shared.write(PLAN,p);j['goal_execution'][KEY].update(status='sample-ready',protocol=shared.rel(PLAN),protocol_sha256=shared.sha(PLAN),run_id=run)
    j['staged_training_request'].update(current_stage=STAGE,current_protocol=shared.rel(PLAN),current_protocol_frozen=True);shared.write(shared.PROJECT,j)
def main(op):
    if op=='freeze':return freeze()
    if op=='archive-video':
        import run_getup_knee_amplitude as previous
        import render_getup_contact_knee as renderer
        with patch.multiple(shared,PLAN=previous.PLAN,OUT=previous.OUT):
            return renderer.main(archive_destination=OUT,edge_rows=shared.read(OUT/'archive-edge.json')['roles'])
    with patch.multiple(shared,KEY=KEY,STAGE=STAGE,OUT=OUT,PLAN=PLAN):
        if op=='sample':return shared.main(op)
        if op=='score':
            import score_getup_contact_knee as score
            return score.main()
        if op=='render':
            import render_getup_contact_knee as renderer
            from analyze_getup_head_edge import analyze
            analyze('formal')
            return renderer.main(edge_rows=shared.read(OUT/'formal-edge.json')['roles'])
        raise ValueError(op)
if __name__=='__main__':main(sys.argv[1])

