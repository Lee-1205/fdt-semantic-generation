"""V1202. V1202. Source-only comparison of event detection policies, original decoder features retained."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==420 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

A=Path('research/artifacts')
def loc(i,n):return A/('ed_v%s_dec17'%i)/n
def read(i,n):return json.loads(loc(i,n+'.json').read_bytes())
def load(i,n):return np.load(loc(i,n+'.npz'),allow_pickle=False)
def save(n,**kw):
    guard()
    with (root/(n+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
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

from compare_ed_v1202 import compare
from evidence_ed_v1200 import revised
W=dict(load(1185,'mapping'));models=dict(load(1201,'models'))
calls=0;other=0;table={}
def limit():
    global calls
    guard();calls+=1
    assert calls<=310
for name,i,key in [["cross",1178,"source"],["fresh",1170,"source"],["dev",1093,"dev_words"],["transfer",1121,"words"],["new",1186,"source"],["names",1195,"source"],["challenge",1199,"source"]]:
    lines=read(i,key)
    if name=='challenge':
        pred,positions=correct(lines,g,bank,index,W,guard)
        other+=4
    else:pred=dict(load(1196,'tags')if name=='names'else load(1188,name+'_tags'))
    t,new=revised(lines,g,pred,guard)
    changed=int((t!=new).sum())
    paths=['syntax','natural','mixed','trusted']
    out={};startcalls=calls
    jobs=[(name,new,paths)]
    if name=='challenge':
        if not changed:paths.insert(0,'base')
        else:jobs.insert(0,('prior',t,['base']))
    for key,tags,arms in jobs:
        guard();n=calls
        d0,nc=compare(key,arms,models,save,lines,tags,net,g,index,bank,load,read,guard,limit)
        assert calls-n==nc
        other+=4+2*len(arms);out.update(d0)
        assert calls+other<=420
    table[name]=dict(paths=out,changes=changed,calls=calls-startcalls)
assert not torch.cuda.is_initialized() and all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
record('counts',dict(table=table,calls=calls,other=other))

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls+other,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
