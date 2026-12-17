"""V1011. Decode and score unmodified predictions post hoc. No model adaptation."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
watch=Watch();watch.check(True)
start=time.monotonic()
def sha(f):
    h=hashlib.sha256()
    with Path(f).open('rb')as z:
        for b in iter(lambda:z.read(2**20),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser()
p.add_argument('--plan',required=True);p.add_argument('--output',required=True);p.add_argument('--preflight',action='store_true',required=True)
args=p.parse_args()
root=Path(args.output)
plan=json.loads(Path(args.plan).read_bytes())
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


import torch
torch.set_num_threads(2)
A=Path('research/artifacts')
def get(p):return json.loads(p.read_text(encoding='utf-8-sig'))
d=Path('runs/ed_v1010_dec17')
run=get(d/'result.json');n=get(d/'root_terminal_native.json');fin=get(d/'final_status.json')
assert not n['remaining'] and n['ownerExit']==fin['exit_code']==0 and fin['status']=='COMPLETE' and fin['exit']['all_owned_processes_gone']
assert len(n['seen'])==4 and run['plan_SHA']==sha(d/'plan.json')==n['sha']
assert run['updates']==3456 and run['calls']['infer']==210 and len(set(run['seeds']))==1
assert not set(Path(k).name for k in get(d/'plan.json')['files'])&{'english.json','evaluation.npz','fresh.json','test.json','inputs.json','labels.json'}
for f,h in get(d/'plan.json')['files'].items():guard();assert sha(f)==h
q=A/'ed_v1009_dec17'
data=np.load(q/'evaluation.npz')
words=get(q/'english.json');y=data['y'];train=data['train'];held=data['test']
assert len(words)==5355 and len(set(train)&set(held))==0
order=np.load(q/'order.npz')['order']
senses=get(A/'ed_v998_dec17/audit.json')['serve']
four=['01079961','02714981','01182648','02416751']
res={}
cases={}
for arm in ['graph','joint']:
    for i in [432,1728]:
        guard()
        t=torch.load(d/(arm+'_'+str(i)+'.pt'),weights_only=True,map_location='cpu')
        assert t['plan']==n['sha']and t['arm']==arm and t['step']==t['cursor']==len(t['history'])==i
        assert t['completed']==t['calls']['train']==i+1728*int(arm=='joint')
        assert t['gpu'].dtype==torch.uint8 and t['accum']==0 and t['scaler']==None and np.array_equal(t['order'].numpy(),order)
        assert t['rows']==len(train)*i//72 and len(t['optimizer']['state'])==len(t['model'])
        assert all(int(z['step'])==i and torch.isfinite(z['exp_avg']).all()and torch.isfinite(z['exp_avg_sq']).all()for z in t['optimizer']['state'].values())
        assert all(torch.isfinite(z).all()for z in t['model'].values())
        if i==432:history=t['history']
        else:assert t['history'][:432]==history
        del t
    u=dict(np.load(d/(arm+'.npz')))
    out=u['basis']
    if arm=='graph':assert out[58228]==out[58233]
    assert all((t>=0).all()and(t<len(words)).all()for t in u.values())
    def accuracy(ix):return [int((out[ix]==y[ix]).sum()),len(ix)]
    r=dict(train=accuracy(train),held=accuracy(held),lessons=[[words[y[senses[l][0]]],words[out[senses[l][0]]]]for l in four])
    for name in ['fresh','test']:
        rows=get(A/('ed_v1007_dec17/'+name+'.json'))
        items=[]
        for item in rows:
            k=senses[item['gold']][0];pos=item['site']
            row=dict(seen=bool(k in train),guided=item['gold']in four,site=pos,target=words[y[k]]if y[k]>=0 else None,oracle=words[out[k]])
            for mode in ['prior','fit8','normal','rotate']:
                row[mode]=words[u[name+'_'+mode][pos]]
            items.append(row)
        cases[name+'_'+arm]=items
        for category in [True,False]:
            part=[t for t in items if t['guided']==category and t['target']is not None]
            r[name+('_guided' if category else '_other')]=dict(n=len(part),**{k:sum(t[k]==t['target']for t in part)for k in ['oracle','prior','fit8','normal','rotate']})
    res[arm]=r
z=get(A/'ed_v974_dec17/details.json')
for arm in ['graph','joint']:
    u=dict(np.load(d/(arm+'.npz')))
    for method in ['prior','fit8','normal','rotate']:
        p=u['new_'+method]
        both=[]
        for pair in z:
            if pair[0]['word']!='serve':continue
            both.append(all(y[t['gold']]==p[t['site']]for t in pair))
        assert len(both)==32
        res[arm]['paired_'+method]=[sum(both[:16]),sum(both[16:])]
with (root/'readout.json').open('x')as f:json.dump(cases,f)
with (root/'summary.json').open('x')as f:json.dump(res,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
