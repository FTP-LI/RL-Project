"""Pair each modified world with both original responses before sustained forward margin loss."""
import csv
from pathlib import Path
import numpy as np
from check_getup_neck_target_handoff import ROOT,write_rows

def main(key='getup_forward_support'):
    out=ROOT/'records/reports'/key.replace('_','-')
    def index(name):
        with (out/name).open() as f:return {(r['role'],int(r['world']),int(r['control'])):r for r in csv.DictReader(f)}
    tr=index('braking-traces.csv');mom=index('estimated-support-moment.csv')
    import json
    roles=json.loads((out/'decision.json').read_bytes())['role_order'][1:];rows=[]
    for w in (176,223,404,428,677):
        for k in range(400,426):
            a,b,c=[tr[r,w,k] for r in roles];ma,mb,mc=[mom[r,w,k] for r in roles]
            def span(key,a,b,c):
                vals=[float(c[key])-float(orig[key]) for orig in (a,b)]
                return min(vals),max(vals)
            low,high=span('forward_speed_m_s',a,b,c)
            vals=[min(abs(float(c['left_measured_rad'])-float(orig['left_measured_rad'])),
                      abs(float(c['right_measured_rad'])-float(orig['right_measured_rad']))) for orig in (a,b)]
            cp=span('cop_ahead_of_com_mm',ma,mb,mc) if all(r['cop_ahead_of_com_mm'] for r in (ma,mb,mc)) else ('','')
            rows.append(dict(world=w,control=k,elapsed_ms=(k-400)*20,min_ankle_angle_change_against_both_rad=min(vals),
                min_forward_speed_change_m_s=low,max_forward_speed_change_m_s=high,
                min_estimated_cop_change_mm=cp[0],max_estimated_cop_change_mm=cp[1],
                head_free_in_all_three_windows=int(not any(int(r['head_contact_in_centered_window']) for r in (ma,mb,mc))),
                candidate_vertical_force_residual_bw=float(mc['inferred_vertical_force_bw'])-float(mc['solved_both_feet_bw'])))
    write_rows(out/'paired-early-response.csv',rows)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('stage',nargs='?',default='getup_forward_support');main(parser.parse_args().stage)
