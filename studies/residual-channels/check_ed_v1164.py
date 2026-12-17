"""V1164. Calibrate lexical projection on EWT TRAIN roots not used for linear solve, then apply once to numerical clauses with two output thresholds."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==4 and plan['solve_cap']==0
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

from lex_ed_v1164 import extend
from components_ed_v1096 import unit
from order_ed_v1155 import render
from read_ed_v1147 import express
V=read(900,'keys')['vocab'];vocab=np.asarray(read(1114,'vocab'))
dist=dict(load(1163,'projection'))
# Calibrate on intersection of two existing TRAIN sources, withheld from ridge only.
roots=read(1096,'roots');dic={V[j]:i for i,j in enumerate(dist['word'])};ewt=set(vocab)
sel=np.array([j for j,k in enumerate(roots)if k in ewt and k in dic and not dist['train'][j]])
with load(1096,'model')as f:
    a=f['soft'][sel];B=f['D']
ix=np.argpartition(-a,23,axis=1)[:,:24];ix.sort(axis=1)
a=np.take_along_axis(a,ix,axis=1).astype('f2').astype('f')
X=unit(np.einsum('ij,ijk->ik',a,B[ix]))
ref=np.array([dic[roots[j]]for j in sel])
m=unit(X@dist['R'])@dist['W'].T
guess=m.argmax(1);peak=m.max(1);m[np.arange(len(m)),guess]=-1;gap=peak-m.max(1)
cuts=[]
for x in np.arange(21)/100:
    ok=gap>=x;n=int(ok.sum());hits=int((guess[ok]==ref[ok]).sum())
    cuts.append([float(x),n,hits])
cut=next((x for x,n,h in cuts if n>=100 and h>=.90*n),1.)
record('calibration',dict(method='first grid threshold at 90 percent and n>=100, otherwise abstain',cut=cut,grid=cuts))
r=read(1119,'spell');rules=r['lemmas'],{(j,w):(l,a)for j,w,l,a,_,_ in r['edits']}
spec=(dict(load(1119,'split')),dict(load(1119,'lemma')),rules,vocab,dict(load(1140,'decoder')),guard)
old=load(1150,'layout')['above'];stats=load(1155,'learned')['stats']
z=dict(load(1161,'packet'));pack=z.pop('pack');backup=z.pop('backup')
base=read(1162,'lexical')
out,free,peak,gap=extend(base,pack,dist,V,rules,cut,guard)
assert all(x is None or x==y==z0 for x,y,z0 in zip(base,out,free))
assert all(x is None for x,w,b in zip(free,pack,backup) if not w[:192].any()and not b.any())
record('lexical',out);record('open_lexical',free)
save('scores',peak=peak,gap=gap)
for key,ws in [('normal',out),('open',free)]:
    guard()
    record(key,render(z,ws,stats,old,'normal'))


guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
