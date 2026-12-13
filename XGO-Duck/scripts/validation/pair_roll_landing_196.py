"""Separate onset and diagnostic force readbacks from previously missing data."""
from audit_roll_landing_196 import *
with (OUT/"worlds.csv").open() as f:pop=list(csv.DictReader(f))
names=["original-a","original-b","candidate-a","candidate-b"]
ids=[{int(x["world"]) for x in pop if x["arm"]==arm and x["ready"]=="1"} for arm in names]
changed=[{int(x["world"]) for x in pop if x["arm"]==arm and x["changed"]=="1"} for arm in names[2:]]
a,b,c,d=ids
trigger=changed[0]|changed[1]
rows=[]
for w in range(896):
    if w not in trigger|(a^b)|(c^d)|(a^c):continue
    rows.append(dict(world=w,original_a=int(w in a),original_b=int(w in b),candidate_a=int(w in c),candidate_b=int(w in d),
        triggered_a=int(w in changed[0]),triggered_b=int(w in changed[1])))
table(OUT/"paired.csv",rows)
old=OUT.parent/"roll-contact-775"
source=read(old/"decision.json")
data=[]
for arm in names:
    f=RAW.parent/"roll-contact-775"/arm/"selected-first/entry/window.npz"
    assert digest(f)==source["files"][arm]["window.npz"]
    with np.load(f) as z:
        for k in range(640,651):
            mask=(z["ms"]>(k-601)*20)&(z["ms"]<=(k-600)*20)
            assert mask.sum()==20
            v=z["load"][mask,196,2:].mean(0)
            data.append(dict(archive=arm,k=k,left_bw=v[0],right_bw=v[1]))
table(OUT/"archived-loads.csv",data)
print("triggered",len(trigger),"untriggered switches",len((c^d)-trigger))
print("untriggered admissions", [len(g-trigger) for g in ids])
print("gains/losses",sorted((c&d)-(a|b)),sorted((a&b)-(c|d)))
print("non-triggered all",not (((c&d)-(a|b)|(a&b)-(c|d))&trigger))

# k659 is the last recorded frame before the ankle cap could influence dynamics.
pitch=[]
for arm in names:
    with np.load(RAW/arm/"selected-first/entry/window.npz") as z:
        pitch.append({k:z[k] for k in ("weighted","ground_contact","qpos","angle","qvel","head_contact","actual","angular_velocity")})
checks=[]
for j in (0,2):
    left,right=pitch[j:j+2]
    for w in sorted(ids[j]^ids[j+1]):
        def gaps(x):
            return " ".join(str(k) for k in range(624,647) if not x["ground_contact"][k-601,w])
        def at(x):
            return float(x["weighted"][58,w])
        def peak(x):
            return float(np.max(x["weighted"][:59,w]))
        x,y=left,right
        checks.append(dict(group=names[j].split("-")[0],world=w,ready_a=int(w in ids[j]),ready_b=int(w in ids[j+1]),changed=int(w in trigger),
            missing_a=gaps(x),missing_b=gaps(y),angle_a=x["angle"][58,w],angle_b=y["angle"][58,w],
            weighted_a=at(x),weighted_b=at(y),peak_a=peak(x),peak_b=peak(y),crossed_only_in_pass=int((peak(x)>=330)==(w in ids[j]) and (peak(y)>=330)==(w in ids[j+1]))))
table(OUT/"before.csv",checks)
for kind in ("original","candidate"):
    segment=[v for v in checks if v["group"]==kind]
    print(kind,len(segment),sum(r["crossed_only_in_pass"] for r in segment),sum(r["missing_a"]!=r["missing_b"] for r in segment))
    print("untouched",sum(r["crossed_only_in_pass"] and not r["changed"] for r in segment))
for t in pitch:
    print("196 at 659",t["qvel"][58,196,4],t["qpos"][58,196,20],t["weighted"][58,196])

# Follow the untouched case back to the first saved control interval.
early=[]
for i in range(59):
    a,b=pitch[2:]
    def at77(key):return np.max(np.abs(a[key][i,77]-b[key][i,77]))
    row=dict(k=i+601,max_target_delta_rad=at77("actual"),max_omega_delta_rad_s=at77("angular_velocity"))
    for name,x in zip(("a","b"),(a,b)):
        for key in ("ground_contact","head_contact","angle","weighted"):
            val=x[key][i,77]
            row[key+"_"+name]=int(val) if key.endswith("contact") else float(val)
    early.append(row)
table(OUT/"early-77.csv",early)
