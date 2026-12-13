from recount_roll_boundary_77 import root,rows

def main():
    assert __debug__
    data=root/'roll-contact-proxy'
    events=rows(data/'worlds.csv')
    scores=rows(data/'summary.csv')
    assert len(scores)==4 and len(events)==3568
    for s in scores:
        part=[r for r in events if s['role']==r['role'] and s['arm']==r['arm']]
        assert len(part)==len(set(v['world'] for v in part))==int(s['n'])
        d=[int(x['contact'])-int(x['imu']) for x in part]
        assert all(0<=k==int(v['early']) and (k>0)==(int(v['left'])+int(v['right'])==1) for k,v in zip(d,part))
        assert all(int(v["amplitude_changed"])==int(int(v["imu"])==650<int(v["contact"])) for v in part)
        assert sum(k>0 for k in d)==int(s['early'])==int(s['one_foot'])
        assert sum(int(x["amplitude_changed"]) for x in part)==int(s["amplitude_changed"])
        assert max(d)*20==int(s['max_early_ms'])
    early=[v for v in events if int(v['early'])]
    print('PASS',len(events),'trials',len(early),'early',len(set(z['world'] for z in early)),'IDs',sum(int(z['amplitude_changed']) for z in events),'amplitude changes')

if __name__=='__main__':main()
