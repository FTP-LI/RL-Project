"""Recompute the walking-command entrance and roll-landing counts after downloading the report."""
from pathlib import Path
import csv
import json

def main():
    directory=Path(__file__).resolve().parents[2]/'records/reports/roll-neck-pulse-timing'
    result=json.loads((directory/'decision.json').read_bytes())
    with (directory/'world-results.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    sets=[];all_commands=[]
    for role,report in result['roles'].items():
        selected=[x for x in rows if x['role']==role]
        assert len(selected)==896 and {int(x['world']) for x in selected}==set(range(896))
        rolls=sum(int(x['roll_entered']) for x in selected);landed={int(x['world']) for x in selected if int(x['landed'])}
        assert rolls==report['rolls'] and len(landed)==report['landed'];sets.append(landed)
        counts={}
        for cmd,n in report['admission'].items():
            group=[x for x in selected if x['command']==cmd]
            counts[cmd]=sum(int(x['admitted']) for x in group)
            assert len(group)==128 and counts[cmd]==n and all(not int(x['admitted']) or int(x['landed']) for x in group)
        assert len(counts)==7 and sum(counts.values())<=len(landed)
        start=625 if role=='neck-40ms-earlier' else 627
        assert report['sent_controls']==list(range(start,start+5))
        all_commands.append(counts);print(role,len(landed),min(counts.values()),report['sent_controls'])
    a,b,c=sets;n=all_commands[-1]
    assert sorted(c-(a|b))==result['new_landings_vs_both'] and sorted((a&b)-c)==result['lost_landings_vs_both']
    reachable=len(c)>=812 and sum(n.values())>=852 and min(n.values())>=122
    assert reachable==result['original_route_still_reachable']
    print('Original route reachable at command entry:',reachable)

if __name__=='__main__':main()
