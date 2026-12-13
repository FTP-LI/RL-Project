"""Verify all reported admissions and count exact actuator response rows with standard Python."""
from recount_roll_boundary_77 import root,rows,read,sha,check
def main():
    assert __debug__
    p=root/'roll-pitch-response'
    for role in ("selected-first","selected-repeat"):
        z=[r for r in rows(p/'response.csv') if r['role']==role]
        assert list(map(lambda x:int(x['k']),z))==list(range(621,633))
        v=[r for r in z if 624<=int(r['k'])<=627]
        n=sum(int(r['n']) for r in v)
        assert n==17840 and all(r["at_max"]==r["n"]==r["smooth_changed"] for r in v)
        print(role,sum(int(r["torque_changed"]) for r in v),"/",n)
        samples=[r for r in rows(p/'examples.csv') if r['role']==role]
        assert [int(r['begin_ms']) for r in samples]==list(range(400,640,4))
    q=root/'roll-pitch-window'
    assert check(q.name)==read(root/'roll-head-load/decision.json')['source']
    assert read(q/'decision.json')['metrics']['original']==read(root/'roll-head-load/decision.json')['metrics']['original']
    for arm in rows(q/'support.csv'):
        if arm['subset']!='all':continue
        z=[r for r in rows(q/'detail.csv') if r['arm']==arm["arm"]]
        assert len(z)==int(arm["n"])
        assert abs(sum(float(r['speed632']) for r in z)/len(z)-float(arm['speed632']))<1e-5
    assert sha(q/'window.mp4')==read(q/'clip.json')['sha256']
    print('PASS: actuator rows, entry counts and replay hash')
if __name__=="__main__":main()
