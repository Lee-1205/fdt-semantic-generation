"""V994. Recompute all sites on independent English author panel with frozen numeric cues."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


import torch
from evidence_ed_v943 import expand,unpack,posterior
from usage_ed_v944 import predict
from grammar_ed_v966 import route
from residual_ed_v970 import split
from semantic_sets_v908 import Memberships,terms
torch.set_num_threads(2);torch.set_num_interop_threads(1)
A=Path('research/artifacts')
raw=json.loads((A/'ed_v993_dec17/test_inputs.json').read_bytes())
r=Memberships(A/'ed_v908_dec17/membership.pt','ca657a12893f6fce5edc6191e662507a1d4b0dce246a3f81b244162905ad9d03')
g=dict(np.load(A/'ed_v942_dec17/definition.npz'))
prior=dict(np.load(A/'ed_v933_dec17/graph.npz'))
usage=dict(np.load(A/'ed_v944_dec17/usage.npz'))
cache={}
def capture(mod,a,y):cache[0]=y
r.model.shared[2].register_forward_hook(capture)
calls=0
def read(mode):
    global calls
    guard()
    words=[terms(line)[:-1]for line in raw]
    assert len(words)==32 and len(set(raw))==32

    ids=[np.array([r.vocab.get(v,1)for v in u],'i')for u in words]
    row=np.r_[0,np.cumsum(list(map(len,ids)))]
    # Keep every input token, including the connector on the right of a cut.
    # No cue word is specified by the inference driver.
    offsets=np.load(A/'ed_v955_dec17/boundary.npz')
    anchors=set(offsets['accept'].tolist());p=offsets['confidence']
    rg=np.random.default_rng(956)
    spans=[]
    for line in ids:
        marks=[j for j in range(3,len(line)-2) if line[j]in anchors]
        if mode!='full'and marks:
            if mode=='random':
                marks=sorted(rg.choice(np.arange(3,len(line)-2),len(marks),replace=False).tolist())
            cuts=[0]+marks+[len(line)]
            spans.extend(line[l:h]for l,h in zip(cuts,cuts[1:]))
        else:spans.append(line)
    ids=spans
    o=np.r_[0,np.cumsum(list(map(len,ids)))]
    x=np.concatenate(ids)
    tok=torch.nn.utils.rnn.pad_sequence([torch.from_numpy(u).long()for u in ids],batch_first=True)
    mask=tok>0
    def infer():
        global calls
        calls+=1;assert calls<=2
        kp,kc,raw0=r.read(tok,mask)
        return kp[mask].numpy(),kc[mask].numpy(),raw0[mask].numpy(),cache[0][mask].numpy()
    base,context,fullnn,K=infer()
    assert all(np.array_equal(y,z)for y,z in zip((base,context,fullnn,K),infer()))
    hit=np.zeros(len(g['idf']),bool)
    b=np.concatenate([expand(v,prior,g,hit)for v in ids])
    owner,col=unpack(g['ext'],x);h=g['more'][col]
    kc,local=predict(x,o,owner,h,K,usage,guard)

    graph=8*b[:,1];gloss=np.log1p(b[:,2])
    freq=np.log(.25+usage['size'][h])
    fit=4*kc+.7*local
    auto=graph+gloss
    logits=dict(graph=graph,gloss=gloss,auto=auto,freq=freq,learned=fit,no_prior=fit+auto,
        with_prior=freq+fit+.5*auto,prior_fit=freq+fit)
    out=dict(o=o,row=row,x=x,base=base,context=context,fullnn=fullnn,K=K,
        ptr=np.r_[0,np.cumsum(np.diff(g['ext'])[x])],key=h)
    for k,u in logits.items():out[k]=posterior(owner,u,len(x))
    assert all(np.isfinite(z).all()for z in out.values())
    return out

q=read('scoped')
z=dict(np.load(A/'ed_v966_dec17/model.npz'))
pred=route(q['x'],q['o'],q['ptr'],q['key'],q['no_prior'],q['context'],z,guard)
pred.update(split(q['x'],q['ptr'],q['key'],pred['local'],q['context'],q['base'],z))

from association_ed_v982 import compile_space,infer,supervised
space=compile_space(g,dict(np.load(A/'ed_v981_dec17/memory95.npz')),guard)
x,o,ptr,h=(q[k] for k in ['x','o','ptr','key'])
own=np.repeat(np.arange(len(x)),np.diff(ptr))
a=infer(x,o,ptr,h,g,space,guard)
b=supervised(x,o,ptr,h,dict(np.load(A/'ed_v982_dec17/all.npz')),guard)
for name,base,margin in [('expanded','local',2*a+.7*b),('with_prior','joint',2*a+.7*b),('all','local',.7*b)]:
    pred[name]=posterior(own,np.log(np.maximum(pred[base],1.e-27))+margin,len(x))
assert calls==2 and not torch.cuda.is_initialized()
with (root/'scoped.npz').open('xb')as fp:np.savez(fp,**q)
with (root/'scores.npz').open('xb')as fp:np.savez(fp,**pred)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
