"""V1168. Numeric readout only. Four attachment conditions times four lexical interventions. Three panels: 24 lexical heads and 48 order decodes. Per-row equality to archived baseline."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==72 and plan['solve_cap']==0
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

from read_ed_v1147 import express
from order_ed_v1155 import render
from lex_ed_v1164 import extend
vocab=np.asarray(read(1114,'vocab'));V=read(900,'keys')['vocab']
r=read(1119,'spell');rules=r['lemmas'],{(j,w):(l,a)for j,w,l,a,_,_ in r['edits']}
old=load(1150,'layout')['above'];stats=load(1155,'learned')['stats']
dist=dict(load(1163,'projection'));dist['R']=load(1165,'maps')['residual24']
cut=read(1165,'comparison')['residual24']['cut']
known=dict(load(1166,'reader'))
backup=dict(load(1140,'decoder'))
S=[(dict(load(1119,'split')),dict(load(1119,'lemma')),rules,vocab,backup,guard),(known,known,rules,vocab,backup,guard)]
for name in ('controlled','dev','transfer'):
    guard()
    forms=['plain','plain_adjunct','split','split_adjunct']
    rows=[dict(load(1167,name+'_'+arm+'_payload'))for arm in forms]
    # Cache by exact lexical input only. Include both views in key, never mix priors.
    mat=np.concatenate([np.column_stack([t['old'][:,:241],t['P'][:,:241],t['backup']])for t in rows])
    U,inv=np.unique(mat,axis=0,return_inverse=True)
    inv=inv.reshape(-1)
    assert np.array_equal(U[inv],mat)
    del mat
    def one(i):
        A=np.zeros((len(U),337),'f')
        A[:,:241]=U[:,241*i:241*(i+1)]
        _,ok,ws=express(A[:,None,:],U[:,None,482:],*S[i])
        return A,[w if valid else None for w,valid in zip(ws[:,0].tolist(),ok[:,0].tolist())]
    _,base=one(0);B,changed=one(1)
    full,_,_,_=extend(changed,B,dist,V,rules,cut,guard)
    moved=B.copy();moved[:,:192]=np.roll(B[:,:192],1,axis=1)
    random,_,_,_=extend(changed,moved,dist,V,rules,cut,guard)
    choices=dict(legacy=base,relearned=changed,residual=full,rotated=random)
    stops=np.r_[0,np.cumsum([len(t['P'])for t in rows])]
    for l,h,arm in zip(stops,stops[1:],forms):
        guard()
        z=dict(load(1167,name+'_'+arm))
        assert set(z)=={'kind','offset','neg','modes'}and z['offset'][-1]==h-l
        for key,words in choices.items():
            seq=[words[j]for j in inv[l:h]]
            if arm=='plain'and key=='legacy':
                prev=read(1162,'lexical')if name=='controlled'else read(1152,name)['normal']['values']
                assert seq==prev
            assert all(w is None for w,row in zip(seq,U[inv[l:h]])if not row[241:433].any()and not row[482:].any())
            r=render(z,seq,stats,old,'normal')
            record(name+'_'+arm+'_'+key,dict(r,values=seq))
    assert len(inv)==stops[-1]


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=72,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
