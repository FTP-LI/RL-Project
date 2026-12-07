"""Pair the two originals with the candidate through the late target transition."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'records/reports/getup-settled-target'
ROLES=('original-target-first','original-target-repeat','eight-degree-with-tracking')


def main():
    with (REPORT/'two-scene-stability.csv').open() as f:
        samples={(int(r['world']),r['role'],int(r['state'])):r for r in csv.DictReader(f)}
    rows=[]
    for world in (428,223):
        for control in range(335,550+1):
            refs=[samples[world,r,control] for r in ROLES[:2]]
            candidate=samples[world,ROLES[-1],control]
            row=dict(world=world,state=control,elapsed_ms=(control-335)*20)
            for metric in ('height_mm','tilt_deg','angular_speed_rad_s'):
                original=[float(x[metric]) for x in refs]
                observed=float(candidate[metric])
                row[metric]=observed
                row[metric+'_min_difference']=observed-max(original)
                row[metric+'_max_difference']=observed-min(original)
            row['head_contact']=candidate['head']
            row['stable']=candidate['stable']
            if control==335:
                assert all(abs(v)<1e-6 for k,v in row.items() if k.endswith('difference'))
            rows.append(row)
    with (REPORT/'paired-response.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)


if __name__=='__main__':main()
