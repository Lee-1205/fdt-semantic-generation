"""V1062. Post-run independent score and audit. No inference. Run only once in the local research root."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>110*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_STATUS_SCOPE_20261217_evidence')
import numpy as np
keys=list(map(str,range(1058,1061)))
fail=set()
audit={}
for num in keys:
    q=art(num);guard()
    row=dict(files={p.name:sha(p)for p in q.iterdir()if p.is_file()})
    if num not in ['993','1001','1002']:
        t=q/'cpu_preflight_owned/final_status.json';a=read(t)
        assert a['actual']['identity_verified']and a['exit']['all_owned_processes_gone']and a['launches']==1
        assert a['status']==('STOPPED'if num in fail else 'CPU_PREFLIGHT_PASS')
        plan=read(q/'proposal.json')
        assert plan['authorized']==False
        for path,d in plan['files'].items():
            guard();assert sha(path)==d
        if num not in fail:
            assert a['worker_exit_code']==0 and a['report']['plan_SHA']==row['files']['proposal.json']
            if num=='1060':assert a['report']['calls']['probe']==plan['preflight_max_calls']
            else:assert a['report']['updates']==0 and a['report']['calls']==plan['max_calls']
        if num in ('1059','1060'):
            assert not any(Path(p).name in {'training.json','labels.json','status_data_ed_v1058.py'}for p in plan['files'])
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row

for n in ['1060']:
    d=Path('runs/ed_v'+n+'_dec17')
    nat=read(d/'root_terminal_native.json')
    t=read(d/'final_status.json');q=read(d/'result.json')
    assert nat['sha']==q['plan_SHA']==sha(d/'plan.json') and len(nat['seen'])==4
    assert nat['ownerExit']==t['exit_code']==0 and not nat['remaining'] and t['exit']['all_owned_processes_gone']
    assert t['status']=='COMPLETE'and t['launches']==1 and t['actual']['identity_verified']
    assert read(d/'progress.json')['phase']=='terminal' and read(d/'latest.json')['updates']==q['updates']
    for k,h in q['exports'].items():guard();assert sha(d/k)==h
    audit[n]['gpu']=dict(plan=q['plan_SHA'],terminal=sha(d/'final_status.json'),result=sha(d/'result.json'),native=sha(d/'root_terminal_native.json'),all_gone=True)
import torch
torch.set_num_threads(2)
from shard_ed_v747 import state_sha
from collections import Counter
q0=art(1058)
ref=read(q0/'labels.json')
from data_ed_v779 import tokenizer
codec=tokenizer()
order=torch.tensor(np.load(q0/'order.npz')['order']).long()
assert all(torch.equal(torch.sort(row).values,torch.arange(8192))for row in order)
assert len(ref)==8

def decode(u):
    v=u.tolist()
    eos=199998
    b=codec.decode_bytes(v[:v.index(eos) if eos in v else len(v)])
    try:return b.decode('utf-8'),eos in v,True
    except UnicodeDecodeError:return b.decode('utf-8','replace'),eos in v,False
def save(name,data):
    with (E/name).open('x',encoding='utf-8')as f:json.dump(data,f,sort_keys=True,indent=1)
assert q['seeds'][0]==q['seeds'][1] and q['updates']==1536 and sum(q['calls'].values())==1584
results={};raw={};flags={}
for arm in ['lex','full']:
    for step in [192,768]:
        guard()
        k=arm+'_'+str(step)+'.pt'
        s=torch.load(d/k,map_location='cpu',weights_only=True)
        assert s['arm']==arm and s['step']==s['cursor']==len(s['history'])==step and s['epoch']==step//64
        assert s['rows']==step*128 and torch.equal(s['order'],order)
        assert s['frozen']==q['frozen'] and s['plan']==q['plan_SHA']
        assert s['scaler']is None and s['accum']==0 and len(s['gpu']) and len(s['numpy'])==5 and len(s['python'])==3 and len(s['cpu'])
        assert len(s['optimizer']['state'])==len(s['ownership'][0])==len(s['model']) and all(int(st['step'])==step for st in s['optimizer']['state'].values())
        assert all(torch.isfinite(t).all() for t in s['model'].values())
        audit['1060']['gpu'][k]=dict(file=q['exports'][k],state=state_sha(s),rows=s['rows'])
    guard()

    rows={};measures={};flags[arm]={}
    pack=dict(np.load(d/(arm+'.npz')))
    assert all(np.isfinite(a).all()for a in pack.values())
    for key,a in pack.items():
        if not key.endswith('_tokens'):continue
        name=key[:-7]
        target=name[5:]if name.startswith('edit_')else name
        if target=='operator':target='positive'
        rs=ref[target]
        out=[[decode(t)for t in pair]for pair in a]
        gold=[r['y']for r in rs]
        if name=='edit_operator':
            from status_data_ed_v1058 import predicate
            gold=[[f'On {day}, {p} {predicate(j,op[0],0)} {b} {num} {obj}.'for (day,p,b,num,obj,j),op in zip(r['frames'],r['aux'][::-1])]for r in rs]
        hit=np.array([[ok and end and text==y for (text,end,ok),y in zip(pair,expected)]for pair,expected in zip(out,gold)])
        assert hit.shape==(256,2)
        flags[arm][name]=hit
        rows[name]=[dict(y=pair,target=y,ok=h.tolist())for pair,y,h in zip(out,gold,hit)]
        record=dict(both=int(hit.all(1).sum()),events=int(hit.sum()),eos=sum(int(p[1])for z in out for p in z),utf=sum(int(p[2])for z in out for p in z))
        if name in ref:
            op=pack[name+'_op'].argmax(-1);neg=pack[name+'_neg'].argmax(-1)
            action=pack[name+'_action'].argmax(-1)
            aux=np.array([r['aux']for r in rs]);mark=np.array([r['indices']for r in rs])
            pos=pack[name+'_position']==mark
            # The base verb is carried as a distributed slot when the operator is active.
            frame=(op==aux[:,:,0])&(neg==aux[:,:,1])&pos.all(-1)&((op!=0)|(action==aux[:,:,3]))
            correct=np.where(op==0,neg,2)==aux[:,:,2]
            record.update(roles=pos.sum((0,1)).tolist(),op=int((op==aux[:,:,0]).sum()),scope=int((neg==aux[:,:,1]).sum()),frame=int(frame.sum()),status=int(correct.sum()),off=int((frame&~hit).sum()),cut=int((pack[name+'_cut']==np.array([r['cut'][0] for r in rs])).sum()))
        measures[name]=record
    results[arm]=measures;raw[arm]=rows
    print(arm)
    for name,r in measures.items():print(name,r['both'],r['events'],r.get('frame'),r.get('op'),r.get('scope'),r.get('off'))
for k in flags['lex']:
    a,b=[flags[h][k]for h in ('lex','full')]
    results['full'][k]['gained_lost']=[int((b&~a).sum()),int((a&~b).sum())]
for arm,f in flags.items():
    results[arm]['triple']=int((f['upper']&f['inner']&f['positive']).sum())
guard()
E.mkdir(exist_ok=False)
save('audit.json',audit);save('pairs.json',results);save('outputs.json',raw)
print('V1062 PASS',sha(E/'pairs.json'),sha(E/'audit.json'))
