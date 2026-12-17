"""V1037. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_SCOPE_EVENTS_20261217_evidence')
import numpy as np
keys=list(map(str,range(1033,1037)))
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
            if num=='1036':assert a['report']['calls']['probe']==plan['preflight_max_calls']
            else:assert a['report']['updates']==0 and a['report']['calls']==plan['max_calls']
        if num in ('1034','1036'):
            assert not any(Path(p).name in {'training.json','test.json','events_ed_v1033.py'}for p in plan['files'])
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row

for n in ['1036']:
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
q0=art(1033)
ref=read(q0/'test.json')
from data_ed_v779 import tokenizer
codec=tokenizer()
order=torch.tensor(np.load(q0/'order.npz')['order']).long()
assert all(torch.equal(torch.sort(row).values,torch.arange(8192))for row in order)
assert len(ref)==12

def decode(u):
    v=u.tolist()
    eos=199998
    b=codec.decode_bytes(v[:v.index(eos) if eos in v else len(v)])
    try:return b.decode('utf-8'),eos in v,True
    except UnicodeDecodeError:return b.decode('utf-8','replace'),eos in v,False
def save(name,data):
    with (E/name).open('x',encoding='utf-8')as f:json.dump(data,f,sort_keys=True,indent=1)
assert q['seeds'][0]==q['seeds'][1] and q['updates']==1536 and sum(q['calls'].values())==1620
results={};raw={};flags={}
for arm in ['middle','cut']:
    for step in [192,768]:
        guard()
        k=arm+'_'+str(step)+'.pt'
        s=torch.load(d/k,map_location='cpu',weights_only=True)
        assert s['arm']==arm and s['step']==s['cursor']==len(s['history'])==step and s['epoch']==step//64
        assert s['rows']==step*128 and torch.equal(s['order'],order)
        assert s['frozen']==q['frozen'] and s['plan']==q['plan_SHA']
        assert s['scaler']is None and s['accum']==0 and len(s['gpu']) and len(s['numpy'])==5 and len(s['python'])==3 and len(s['cpu'])
        assert len(s['optimizer']['state'])==len(s['ownership'][0])==len(s['model'])-3 and all(int(st['step'])==step for st in s['optimizer']['state'].values())
        assert all(torch.isfinite(t).all() for t in s['model'].values())
        audit['1036']['gpu'][k]=dict(file=q['exports'][k],state=state_sha(s),rows=s['rows'])
    guard()
    rows={};measures={};flags[arm]={}
    pack=dict(np.load(d/(arm+'.npz')))
    for key,a in pack.items():
        if not key.endswith('_tokens'):continue
        mode=key[:-7]

        target=mode if mode in ref else mode[5:] if mode.startswith('edit_')else 'base'
        rs=ref[target];assert a.shape==(256,2,12) and np.isfinite(a).all()
        zz=[[decode(part) for part in line] for line in a]
        hit=np.array([[eos and ok and seq==y for (seq,eos,ok),y in zip(z,r['y'])]for z,r in zip(zz,rs)])
        flags[arm][mode]=hit.all(1)
        rows[mode]=[dict(y=[p[0]for p in z],eos=[p[1]for p in z],valid=[p[2]for p in z],ok=good.tolist())for z,good in zip(zz,hit)]
        record=dict(both=int(hit.all(1).sum()),events=int(hit.sum()),eos=sum(int(p[1])for z in zz for p in z),utf8=sum(int(p[2])for z in zz for p in z))
        if mode+'_pol' in pack:
            gold=np.array([[f[5:]for f in r['f']]for r in rs])
            pos=pack[mode+'_position']==np.array([r['mark']for r in rs])
            action=pack[mode+'_action'].argmax(-1)==gold[:,:,0]
            pol=pack[mode+'_pol'].argmax(-1)==gold[:,:,1]
            verb=pack[mode+'_verb']==np.array([r['verb']for r in rs])
            cut=pack[mode+'_cut']==np.array([r['cut'][0]for r in rs])
            roles=pos.all(-1)
            full=(roles&action&pol)
            m=np.array([r['m']for r in rs])
            record.update(roles=pos.sum((0,1)).tolist(),cut=int(cut.sum()),verb=int(verb.sum()),actions=int(action.sum()),signed=int(pol.sum()),internal=int(full.sum()),internal_both=int(full.all(1).sum()),good_internal_bad_output=int((full&~hit).sum()),modes={int(i):[int((m==i).sum()),int(hit[m==i].sum())]for i in np.unique(m)})
        record['paired']=int((flags[arm]['base']&hit.all(1)).sum())if 'base'in flags[arm]else None
        measures[mode]=record
    results[arm]=measures;raw[arm]=rows
    assert len(measures)==21
    print(arm)
    for name,r in measures.items():print(name,r['both'],r['events'],r.get('internal'),r.get('signed'),r.get('good_internal_bad_output'))
for arm in raw:
    for name,r in results[arm].items():
        r['paired']=int((flags[arm]['base']&flags[arm][name]).sum())
        r['cut_gain_loss']=[int((flags[x][name]&~flags[y][name]).sum())for x,y in [('cut','middle'),('middle','cut')]]
assert all(np.isfinite(z).all()for z in pack.values())
guard()
E.mkdir(exist_ok=False)
save('audit.json',audit);save('pairs.json',results);save('outputs.json',raw)
print('V1037 PASS',sha(E/'pairs.json'),sha(E/'audit.json'))
