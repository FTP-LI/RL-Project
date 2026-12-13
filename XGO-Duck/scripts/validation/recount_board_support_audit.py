"""Read raw, concatenated 240-byte state payloads offline. No board imports or device connections."""
from pathlib import Path
import math,struct,json,sys,csv,io
P=Path(__file__).resolve().parents[2]/'records/reports/board-support-audit'
STATE=struct.Struct('<4sBBH10I6h45f')
def delta(new,old):return (new-old)&0xffffffff
def review(stream,ids):
    prev=None
    while True:
        b=stream.read(STATE.size)
        if not b:return
        if len(b)!=STATE.size:raise ValueError('incomplete payload')
        x=STATE.unpack(b)
        if x[0]!=b'DQS1' or x[1]!=1 or x[3]&~0x7fff or not all(map(math.isfinite,x[20:])):
            raise ValueError('invalid state')
        seq,t,imu=x[4:7];age=delta(t,imu)
        missing=[str(mid) for j,mid in enumerate(ids) if not (x[3]>>j)&1]
        row=dict(sequence=seq,sample_us=t,imu_us=imu,imu_age_us=age if age<2**31 else 'order',imu_ok=x[2]&1,
            missing_motor_ids='|'.join(missing),sequence_gap='',sample_dt_us='',imu_dt_us='',command_seq=x[7],command_age_us=x[8],
            period_us=x[9],report_drops=x[12])
        if prev is not None:
            step=delta(seq,prev[0]);dt=delta(t,prev[1]);it=delta(imu,prev[2])
            row.update(sequence_gap='duplicate' if step==0 else ('order' if step>=2**31 else step-1),
                sample_dt_us=dt if dt<2**31 else 'order',imu_dt_us=it if it<2**31 else 'order')
        yield row
        prev=(seq,t,imu)
def demo(ids):
    def frame(seq,t,i,mask=32767):
        return STATE.pack(b'DQS1',1,1,mask,seq,t,i,5,2000,10000,1000,0,0,0,*([0]*51))
    raw=b''.join([frame(0xfffffffe,0xfffff060,0xffffe890),frame(0xffffffff,6000,4000),
        frame(0,16000,4000,32767^4),frame(2,36000,34000),frame(2,36000,34000),frame(1,26000,24000)])
    a=list(review(io.BytesIO(raw),ids))
    assert a[1]['sample_dt_us']==10000 and a[1]['imu_dt_us']==10000
    assert a[2]['sequence_gap']==0 and a[2]['missing_motor_ids']=='12' and a[2]['imu_dt_us']==0 and a[2]['imu_age_us']==12000
    assert a[3]['sequence_gap']==1 and a[4]['sequence_gap']=='duplicate' and a[5]['sequence_gap']=='order'
    for invalid in [raw[:12],b'FAKE'+raw[4:],raw[:60]+struct.pack('<f',float('nan'))+raw[64:]]:
        try:list(review(io.BytesIO(invalid),ids))
        except ValueError:continue
        raise AssertionError('invalid data accepted')
    return a
def main():
    info=json.loads((P/'source-map.json').read_bytes())
    assert len(info['sources'])==8 and info['size']==STATE.size==240 and info['wire_format']==STATE.format
    assert [x[3] for x in info['state_fields']]==[0,4,5,6,8,12,16,20,24,28,32,36,40,44,48,54,60,120,180]
    assert [i for lo,hi,_ in info['observation'] for i in range(lo,hi)]==list(range(61))
    assert len(info['policy_ids'])==14 and set(info['motor_ids'])-set(info['policy_ids'])=={34}
    if len(sys.argv)==1:
        a=demo(info['motor_ids'])
        for x in a:print(x['sequence'],x['sample_dt_us'],x['imu_dt_us'],x['missing_motor_ids'],x['sequence_gap'])
        print('PASS | 8 source entries | 240 bytes | 61 inputs | 6 synthetic samples | 3 invalid fixtures')
        return
    if len(sys.argv)!=2:raise SystemExit('Usage: python recount_board_support_audit.py [raw-state-payloads.bin]')
    path=Path(sys.argv[1])
    if not path.is_file():raise ValueError('expected a local file')
    with path.open('rb') as f:
        writer=None
        for row in review(f,info['motor_ids']):
            if writer is None:
                writer=csv.DictWriter(sys.stdout,fieldnames=row,lineterminator='\n');writer.writeheader()
            writer.writerow(row)
        if writer is None:raise ValueError('empty input')
if __name__=='__main__':main()
