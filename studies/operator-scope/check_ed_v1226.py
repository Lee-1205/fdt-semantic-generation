"""V1226. Check candidate consistency for unobserved verb forms in E before rerunning frozen binding on changed panels only."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==70 and plan['solve_cap']==0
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

from semantic_ed_v1219 import retag,compare
from morph_ed_v1094 import propose
from spelling_ed_v1120 import spelling
def grammar_with_consistency(lines,t,o,g,edits,index,guard):
    # For unseen regular verb spellings, the default stem may not
    # regenerate the spelling. Consider only lexicalized alternatives.
    changed={}
    for i,line in enumerate(lines):
        if i%128==0:guard()
        for j,x in enumerate(line):
            tag=int(t[o[i]+j]);key=g['tags'][tag];w=x.lower()
            if key not in ('VBD','VBN','VBG') or w in g['seen'] or not w.isascii() or not w.isalpha():continue
            end='ing' if key=='VBG'else'ed'
            if not w.endswith(end) or w+'|v'in g['irregular']:continue
            u=propose(w,key,g)
            if spelling(u,tag,edits)==w:continue
            stem=w[:-len(end)]
            options={stem,stem+'e'}
            if len(stem)>2 and stem[-1]==stem[-2]:options.add(stem[:-1])
            ok=[k for k in options if k!=u and k in index and 'v'in g['known'].get(k,[]) and spelling(k,tag,edits)==w]
            if len(ok)==1:changed[w+'|'+key]=ok[0]
    return dict(g,forms={**g['forms'],**changed}),changed
base_grammar=g
edits={(j,w):(l,a)for j,w,l,a,_,_ in read(1119,'spell')['edits']}
models=dict(load(1205,'models'))
calls=0;other=0;counts={}
def limit():
    global calls
    guard();calls+=1
    assert calls<=62
for name,i,key in [["cross",1178,"source"],["fresh",1170,"source"],["dev",1093,"dev_words"],["transfer",1121,"words"],["new",1186,"source"],["names",1195,"source"],["challenge",1199,"source"],["temporal",1211,"source"],["scope",1216,"source"]]:
    lines=read(i,key);v0=1223 if read(1223,'report')[name]['changed']else 1219
    with load(v0,name+'_scores')as f:tags=f['t'];o=f['o']
    assert np.array_equal(np.diff(o),list(map(len,lines)))
    g,change=grammar_with_consistency(lines,tags,o,base_grammar,edits,index,guard)
    fixed=tags
    if not change:
        counts[name]=dict(changed=0,calls=0);continue
    n=calls
    stored,nc=compare(name,['trusted'],models,save,lines,fixed,net,g,index,bank,load,read,guard,limit)
    assert nc==calls-n
    other+=8
    assert calls+other<=70
    counts[name]=dict(changed=len(change),calls=nc)
assert not torch.cuda.is_initialized()and all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
record('report',counts)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls+other,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
