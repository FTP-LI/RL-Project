"""Read effective simulation sensor timing and noise without constructing a simulation."""
import json
from pathlib import Path
from preflight_nominal_timestep_low_friction import configured
root=Path(__file__).resolve().parents[2]
plan=json.loads((root/'configs/experiments/walk_speed_route.json').read_bytes())
cfg=configured(plan)
terms=cfg.observations["actor"].terms
def fields(t):
    return dict(func=getattr(t.func,'__name__',str(type(t.func))),delay_min=int(t.delay_min_lag),delay_max=int(t.delay_max_lag),period=int(t.delay_update_period),noise=[getattr(t.noise,k,None) for k in ('n_min','n_max')])
data={k:fields(t) for k,t in terms.items() if k in ['joint_pos','joint_vel','base_ang_vel'] or 'grav' in k}
print(data)
print(list(cfg.events.keys()))
(root/'records/reports/offline-slot-rehearsal/timing.json').write_text(json.dumps(data,indent=2)+'\n',encoding="utf8")
