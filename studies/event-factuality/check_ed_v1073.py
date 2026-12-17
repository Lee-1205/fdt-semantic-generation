"""V1073. Observe frozen serve votes and actual word keys in the current encoder."""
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

from scope_inputs_ed_v1034 import encode
A=Path('research/artifacts')
def read(i,s):return (A/('ed_v%d_dec17'%i)/s)
def load(i,s):return dict(np.load(read(i,s+'.npz')))
lookup={q:i for i,q in enumerate(json.loads(read(900,'keys.json').read_bytes())['vocab'])}
t=load(998,'memory2489');g=load(942,'definition');d=load(1005,'domain');b=load(1008,'basis')

from data_ed_v779 import tokenizer
import torch
torch.set_num_threads(2)
codec=tokenizer()


# Diagnostics observe posteriors before projection, without changing the encoder input.
from contexts_ed_v998 import local,vote
from field_ed_v1005 import combine
from carrier_ed_v1008 import xfer
import re
lines=['He will serve the ball.','He will serve a sentence.',
       'They serve first in tennis.','They serve time in prison.',
       'He will serve for the match.','He will serve five years in jail.',
       'After the first set they serve again.','He will serve another term in prison.',
       'She must serve across the net.','She must serve six years behind bars.',
       'The player will serve next.','After conviction he must serve time.']
T=np.load(read(1034,'bpe.npy'))
u=[re.findall(r"[A-Za-z]+|[^\sA-Za-z]",s.lower())for s in lines]
x=np.array([lookup[w]for row in u for w in row])
o=np.r_[0,np.cumsum(list(map(len,u)))]
idx=np.arange(len(x));at=np.where(x==lookup['serve'])[0]
assert len(at)==len(lines)
def query():
    z=local(x,o,idx,t['lex'],t['w'],guard)
    counts=np.diff(g['ext'])[x];ptr=np.r_[0,np.cumsum(counts)]
    site=np.repeat(idx,counts)
    h=g['more'][g['ext'][x[site]]+np.arange(len(site))-ptr[site]]
    cond={}
    for k in [0,2,8]:
        fit=t['fit%d'%k];n=t['count%d'%k]
        post=vote(z,ptr,h,np.sqrt(.25+n[h]).astype('f'),fit,n,guard)
        cond['local%d'%k]=post
    v=combine(x,o,ptr,h,post,d['normal_emb'],d['normal_key'],guard)
    cond['actual']=v
    groups=xfer(b['graph'],b['usage'],h,ptr,v,guard)
    assert np.allclose(np.bincount(site,weights=v,minlength=len(x)),counts>0,atol=2.e-6)
    return {k:np.stack([p[ptr[i]:ptr[i+1]]for i in at])for k,p in dict(cond,ids=h).items()},groups[at]
q,groups=query()
y=encode(lines,lookup,t,g,d,b,guard,codec,T)
assert np.array_equal(y,encode(lines[::-1],lookup,t,g,d,b,guard,codec,T)[::-1])
features=y[np.arange(len(lines)),at-o[:-1]].astype('f')
assert np.allclose(groups.astype('e'),features[:,96:384])
assert np.all(features[:,-128:]==features[:1,-128:]) and np.all(features[:,:96]==features[:1,:96])
assert np.all(q['ids']==q['ids'][0])
assert all(codec.encode_ordinary(s).count(10505)==1 for s in lines)
with (root/'vote.npz').open('xb')as f:np.savez(f,**q,features=features)
with (root/'sentences.json').open('x')as f:json.dump(lines,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
