"""V1113. Encode all EWT streams into prior, sentence cues and predicted grammar only. Two full passes plus two order checks."""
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

from web_ed_v1113 import encode
g=read(1094,'grammar');q=dict(load(1096,'model'))
names=read(1096,'roots');index={w:i for i,w in enumerate(names)}
assert len(g['tags'])==49
stats={}
for part in ['train','dev']:
    lines=read(1093,part+'_words')
    z=encode(lines,g,q,index,guard)
    assert len(z['g'])==(177184 if part=='train'else 25147)
    # A repeated and reversed list of sentences preserves every independent packet.
    ix=np.arange(0,len(lines),37)[::-1]
    ref=encode([lines[j]for j in ix],g,q,index,guard)
    take=np.concatenate([np.arange(z['o'][i],z['o'][i+1])for i in ix])
    for k in z:
        if k!='o':assert np.array_equal(z[k][take],ref[k])
    stats[part]=dict(sentences=len(lines),positions=len(z['g']),checked=len(take),kp=int((z['pw'].max(1)>0).sum()))
    save(part,**z)
save('bank',B=q['D'])
record('checked',stats)

guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
