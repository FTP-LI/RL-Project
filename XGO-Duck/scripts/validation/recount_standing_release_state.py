"""Reader-side release checks. Only the Python standard library is required."""
from pathlib import Path
import csv,json
here=Path(__file__).resolve().parents[2]/'records/reports/standing-release-state'
def read(name):
    return json.loads((here/name).read_bytes())
def rows(name):
    with (here/name).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def main():
    assert __debug__
    a,b=map(read,['save.json','restore.json'])
    for k in ('proof','release_inputs','routing','bytes','archive_sha256'):assert a[k]==b[k]
    assert a['proof']['physical']['counters']==[100,500] and a['proof']['physical']['fields']==346
    motor=rows('motor.csv');later=rows('after-release.csv')
    assert len(motor)==20 and len(later)==30
    for label in read("trace-hashes.json"):
        ticks=[x for x in motor if x['run']==label]
        assert [int(x['motor_tick']) for x in ticks]==list(range(1,6))
        assert int(ticks[0]['worlds_changed'])==0
        if label=='save-selected-first':continue
        assert int(ticks[1]['worlds_changed'])>0
        seq=[x for x in later if x['compared']==label]
        assert [int(x['k']) for x in seq]==list(range(101,111))
        print(label,"motor tick 2",ticks[1]['worlds_changed'],"worlds, feet at 110",seq[-1]['original_feet_changed'])
    print("PASS saved release and first target. Physics differs after release.")
if __name__=='__main__':main()
