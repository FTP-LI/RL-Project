"""Read the old and current get-up models on the same observations of each verified success."""
import numpy as np
import onnxruntime as ort
from analyze_midroll_neck_response import write_csv
from test_roll_neck_pulse_timing import dev,REPORT


def main():
    goals=dev.read(dev.PROJECT)['goal_execution']
    old=goals['getup_neck_limit_matched_trial'];now=goals['neck_contact_full_route']
    cfg=dev.read(dev.ROOT/old['protocol'],old['protocol_sha256'])
    newest=dev.read(dev.ROOT/now['protocol'],now['protocol_sha256'])
    src=dev.ROOT/old['collection'];raw=dev.read(src,old['collection_sha256']);folder=src.parent
    opts=ort.SessionOptions();opts.intra_op_num_threads=1
    settings=[(223,'distributed-repeat','getup-supine-candidate','guidance-supine-choice'),
              (428,'distributed-reference','getup-right-side','getup-right-side')]
    rows=[];table=[]
    for w,role,oldslot,newslot in settings:
        b=raw['branches'][role];path=folder/role/'pre-roll-standing.npz'
        assert dev.sha(path)==b['standing_sha256']
        with np.load(path) as z:
            obs=z['actor_input'][:100,w].copy();sent=z['raw'][:100,w].copy()
        prediction=[]
        for p,slot in ((cfg,oldslot),(newest,newslot)):
            item=p['models'][slot];file=dev.ROOT/item['model']
            assert dev.sha(file)==item['model_sha256']
            net=ort.InferenceSession(str(file),opts,providers=['CPUExecutionProvider'])
            name=net.get_inputs()[0].name
            prediction.append(np.stack([net.run(None,{name:x[None]})[0][0] for x in obs]))
        reference,shadow=prediction
        error=float(np.max(abs(reference-sent)))
        np.testing.assert_allclose(reference,sent,atol=2e-5,rtol=2e-5)
        diff=shadow-reference
        for start,stop in ((0,200),(200,400),(400,600),(600,800),(800,1000),(1000,1500),(1500,2000)):
            part=diff[start//20:stop//20];rms=np.sqrt(np.mean(part*part,axis=0));j=int(np.argmax(rms))
            rows.append(dict(world=w,successful_role=role,start_ms=start,stop_ms=stop,
                recorded_actor_error=error,raw_rms=float(np.sqrt(np.mean(part*part))),
                largest_joint=cfg['walking']['joint_names'][j],largest_joint_rms=float(rms[j]),
                old_model=cfg['models'][oldslot]['model_sha256'],current_model=newest['models'][newslot]['model_sha256']))
        for t in range(len(obs)):
            for j,n in enumerate(cfg['walking']['joint_names']):
                table.append(dict(world=w,release_ms=20*t,joint=n,recorded_raw=float(sent[t,j]),
                    old_model_raw=float(reference[t,j]),current_model_raw=float(shadow[t,j])))
    write_csv(REPORT/'getup-actor-readback.csv',rows)
    write_csv(REPORT/'getup-actor-series.csv',table)
    print([(r['world'],r['start_ms'],r['largest_joint'],round(r['raw_rms'],4)) for r in rows],flush=True)

if __name__=='__main__':main()
