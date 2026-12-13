"""Verify six archived inputs and the paired first state deltas using the public tables."""
from pathlib import Path
import csv
out=Path(__file__).resolve().parents[2]/'records/reports/rise-restore-boundary'
def read(name):
    with (out/(name+'.csv')).open() as f:return list(csv.DictReader(f))
a,b,d=read('pairs'),read('fixed'),read('digests')
assert len(a)==39 and len(b)==312 and len(d)==78
for r in a:
    tag=r['signal']
    group=[x for x in b if x['signal']==tag and x['group']==r['group']]
    assert len(group)==8
    for x in group:assert abs(float(x['first'])-float(x['repeat']))==float(x['delta'])<=float(r['maximum'])
    if tag.startswith('input175_'):
        assert len({x['sha256'] for x in d if x['signal']==tag})==1 and int(r['different'])==0
    if tag=='state176_angular_velocity':print(r['group'],'angular velocity above 0.00002 rad/s',r['over'])
print('Verified six sets of input hashes and 312 paired differences')
