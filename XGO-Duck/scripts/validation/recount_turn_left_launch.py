"""Portable verification of foot events and summary counts from released traces."""
from pathlib import Path
import csv,json,hashlib
OUT=Path(__file__).resolve().parents[2]/'records/reports/turn-left-launch'
def rows(file):return list(csv.DictReader((OUT/file).open()))
def main():
    turns=rows('turns.csv');sig=rows('signals.csv')
    assert len(turns)==499 and len(sig)==2000
    assert len(set((v['role'],v['arm'],v['world']) for v in turns))==499
    clip=json.loads((OUT/'clip.json').read_bytes())
    assert clip['sha256']==hashlib.sha256((OUT/'launch.mp4').read_bytes()).hexdigest()
    assert len(clip['steps'])==clip['frames']==156
    for arm,count,expected in [('full',249,(1559,1555,994,902)),('paired',250,(1197,1200,101,32))]:
        group=[v for v in turns if v['arm']==arm]
        assert len(group)==count
        sample,=[v for v in group if v['world']=='325']
        tr=[v for v in sig if v['arm']==arm]
        assert [int(v['state']) for v in tr]==list(range(1126,2126))
        event=[]
        for side in ['left','right']:
            off=min(int(v['k']) for v in tr if v[side]=='0')
            assert off==int(sample[side])
            assert all(int(v['k'])-off==int(v['from_'+side]) for v in tr)
            event.append(off)
        dual=sum(v['left']==v['right']=='1' for v in tr)
        caps=sum(int(v['limited']) for v in tr)
        assert (*event,dual,caps)==expected
        assert (dual,caps)==(int(sample['dual']),int(sample['limits']))
        assert min(int(v['k']) for v in tr if int(v['limited']))==int(sample['first_limit'])
        for label,sub in [('yaw50',tr[:50]),('yaw2',tr[50:100]),('yaw',tr)]:
            assert abs(sum(float(v['yaw']) for v in sub)/len(sub)-float(sample[label]))<1e-6
        assert all(float(v['input_after'])<=.800001 for v in tr[50:])
        assert all(float(v['yaw'])>.4 and int(v['dual100'])==100 for v in group if v['world']=='820')
        print(arm,'admissions',len(group),'first left/right',event,'dual',dual,'caps',caps)
    print('PASS 499 admissions, 2000 paired case samples, video SHA-256')
if __name__=='__main__':main()
