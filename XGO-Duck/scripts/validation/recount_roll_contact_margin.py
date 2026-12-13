"""Verify the published actuator response and head load summary with the standard library."""
import csv,statistics
from pathlib import Path
OUT=Path(__file__).resolve().parents[2]/'records/reports/roll-contact-margin'
def rows(file):return list(csv.DictReader((OUT/file).open()))
def main():
    table=rows('actuators.csv');worlds=rows('matches.csv');geo=rows('head-points.csv')
    assert len(geo)==100 and len(table)==308 and len(worlds)==1777
    for x in geo:
        assert abs(sum(float(x[k+'_lever'])*float(x[k+'_speed']) for k in ('neck','pitch','yaw','roll'))-float(x['joints']))<1e-5
    for role,count,air,prior,both,pre in [('selected-first',889,62,63,11,57),('selected-repeat',888,72,67,18,68)]:
        tr=[x for x in worlds if x['role']==role]
        off=[x for x in tr if x['new_off']=='1']
        assert len(tr)==count and len(off)==air
        assert sum(int(r['old_off']) for r in tr)==prior
        assert sum(int(r['old_off']) for r in off)==both
        assert sum(float(r['load500'])>.01 for r in off)==pre
        for joint,val in [('neck_pitch',count*5),('head_pitch',0)]:
            row,=[r for r in table if r['role']==role and r['joint']==joint and r['k']=='625']
            assert int(row['torque_minus'])==int(row['torque_plus'])==val
            assert int(row['voltage_sat'])==int(row['n'])-val
        print(role,'prior vs replay',prior,air,'shared',both,'last loaded',pre)
    print('PASS 1777 roll entries, 8885 motor updates per joint in step 625')
if __name__=='__main__':main()
