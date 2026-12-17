"""V1204. Frozen binding and feature extraction on TRAIN only. No evaluation files or labels."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==290 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez(f,**kw)
def record(n,j):
    with (root/(n+'.json')).open('x',encoding='utf-8')as f:json.dump(j,f,allow_nan=False,indent=1)

from lexical_ed_v1166 import lookup,boundaries
from residual_ed_v1165 import project
from event_ed_v1115 import states,language
from pool_ed_v1139 import family
from packet_ed_v1150 import packets
from read_ed_v1147 import binding
from order_ed_v1155 import encode_modes,polarity
from model_ed_v1146 import Binding,predict
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1158)
torch.use_deterministic_algorithms(True)
f=Path('runs/ed_v1146_dec17/tree_1932.pt')
assert sha(f)=='f74d6c11f8e54a0b326bdb5386a2dbfd5e987e4347618507edb5eba43554b048'
state=torch.load(f,weights_only=True,map_location='cpu')
assert state['cursor']==1932 and state['arm']=='tree'
net=Binding('tree').eval().requires_grad_(False)
net.load_state_dict(state['model'],strict=True)

g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}

from grammar_ed_v1187 import correct,make
with load(1096,'model')as f:bank={k:f[k] for k in ('D','soft','counts','lex')}
assert np.array_equal(bank['D'],load(1113,'bank')['B'])

from evidence_ed_v1204 import *
from morph_ed_v1094 import Analyzer
calls=0
def count():
    global calls
    guard();calls+=1
    assert calls<=280
classes=read(1144,'classes');learn=dict(load(1155,'learned'))
report={}
for key in ('fit','contrast'):
    guard()
    if key=='fit':
        with load(1145,'fit')as f:X=f['X'];o=f['o']
        t=X[:,192:241].argmax(1)
    else:
        lines=read(1199,'fit_source')
        parser=Analyzer(g)
        assert all(u.lower()in g['seen']for s in lines for u in s)
        tags=np.array([parser.tags.index(c)for line in lines for _,c in parser.parse(line)])
        _,t=revised(lines,g,dict(base=tags,fuzzy=tags),guard)
        X,o=numeric(lines,g,bank,index,t,guard)
    b,cut,ids,n=forward(net,g,X,o,t,count)
    F=evidence(b,cut,o,t,X,g,classes,learn)
    assert np.isfinite(F).all() and len(X)==len(F)
    cols=np.array([12,13,14,15,16,27])
    with load(1200,key)as prev:
        for j,val in [('o',o),('score',b['logit']),('cut',cut)]:assert np.array_equal(prev[j],val)
        mask=np.ones(F.shape[1],bool);mask[cols]=False
        assert np.array_equal(F[:,mask],prev['F'][:,mask])
    assert F[:,15].sum()>0
    save(key,cols=cols,fix=F[:,cols])
    report[key]=dict(tokens=len(X),rows=len(o)-1,dim=F.shape[1],calls=n,agree=int(F[:,15].sum()))
    del X,b,F
assert not torch.cuda.is_initialized()and all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
record('stats',report)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls+4,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
