"""V1025. Freeze source packets without scoring annotations."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==40 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from report_inputs_ed_v1018 import encode
A=Path('research/artifacts')
def read(i,s):return (A/('ed_v%d_dec17'%i)/s)
def load(i,s):return dict(np.load(read(i,s+'.npz')))
lookup={q:i for i,q in enumerate(json.loads(read(900,'keys.json').read_bytes())['vocab'])}
t=load(998,'memory2489');g=load(942,'definition');d=load(1005,'domain');b=load(1008,'basis')

from contrast_ed_v1022 import panels
from model_ed_v1024 import Report
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1)
T=torch.tensor(np.load(read(1017,'table.npz'))['value'])
net=Report('broad')
state=torch.load('runs/ed_v1024_dec17/broad_768.pt',map_location='cpu',weights_only=True)
assert state['step']==768 and state['arm']=='broad'
net.load_state_dict(state['model']);net.eval()
calls=0
@torch.no_grad()
def infer(x):
    global calls
    out=[]
    for j in range(0,len(x),256):
        guard();calls+=1;assert calls<=40
        pred,(loc,h,q),_=net(torch.from_numpy(x[j:j+256]).float())
        assert pred.isfinite().all()
        out.append(torch.cat([(pred@T.T).argmax(-1),loc.argmax(-1),h.argmax(-1)[:,None],q.argmax(-1)[:,None]],1).numpy())
    return np.concatenate(out)
lines=json.loads(read(1017,'clues_text.json').read_bytes())
out={}
for name,rows in panels(lines).items():
    x=encode(rows,lookup,t,g,d,b,guard)
    out[name]=infer(x)
    assert out[name].shape==(512,27)
with (root/'forms.npz').open('xb')as fp:np.savez(fp,**out)
# Independent aligned cue changes, identical role, polarity and topic plausibility.
mods=['a sentence for drug crimes','a sentence for crimes','a sentence for theft','a sentence for bank robbery','a sentence for murder','a sentence for stealing','a sentence for assault','a sentence for robbery','a sentence for fraud','a sentence for drug theft','time for drug crimes','time for crimes','on active duty','on military duty','on active military duty','on duty in the army','as a soldier','on active duty abroad','on duty as a soldier','on active duty in the navy','in the military','in uniform','in the armed forces','on duty']
# Select a balanced slice, hold everything before the suffix fixed.
seeds=[s.split(' served ')[0]+' served ' if ' served 'in s else s.split(' did not serve ')[0]+' did not serve 'for s in lines[:64]]
pert=[a+u for u in mods for a in seeds]
q=encode(pert,lookup,t,g,d,b,guard)
y=infer(q).reshape(len(mods),len(seeds),27)
assert calls==30
# New combinations not selected to fix a particular cue.
from contrast_ed_v1022 import mutate
other={}
for key in ('did indeed serve','had really served','had never actually served','did not really serve','never actually served'):
    other[key]=infer(encode([mutate(q0,key)for q0 in lines],lookup,t,g,d,b,guard))
with (root/'extra.npz').open('xb')as fp:np.savez(fp,**other)
assert calls==40
with (root/'intervene.npz').open('xb')as fp:np.savez(fp,cues=mods,raw=y)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
