"""V1097. Candidate-free inference. Expose only component packets to the morphology decoder."""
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


from morph_ed_v1094 import Analyzer,TARGET
from combine_ed_v1097 import packet,compose
A=Path('research/artifacts')
def read(i,n):return json.loads((A/('ed_v%d_dec17'%i)/(n+'.json')).read_bytes())
def load(i,n):return dict(np.load(A/('ed_v%d_dec17'%i)/(n+'.npz')))
grammar=read(1094,'grammar')
an=Analyzer(grammar)
q=load(1096,'model')
names=read(1096,'roots');index={w:i for i,w in enumerate(names)}
# All dev tokens are carried. No tag, lemma or label mask at input.
lines=read(1093,'dev_words')
plain=[];pred=[];nums=[];roots=[];mark=[]
for i,line in enumerate(lines):
    if not i%100:guard()
    plain+=an.parse(line,False)
    for word,(lemma,tag) in zip(line,an.parse(line),strict=True):
        pred.append((lemma,tag))
        roots.append(index.get(lemma,-1))
        mark.append(TARGET.index(tag)if tag in TARGET else -1)
        # Canonical base-10 value only. No raw digit buffer or fallback string.
        nums.append(int(word) if word.isascii() and word.isdigit()and len(word)<16 else -1)
with (root/'analysis.json').open('x')as f:json.dump(dict(plain=plain,pred=pred),f)
ix=np.asarray(roots)
# Deploy dense fuzzy memberships as a fixed sparse packet. No lemma IDs in output.
top=np.argsort(-q['soft'],axis=1)[:,:24].astype('i2')
mass=np.take_along_axis(q['soft'],top,axis=1)
addr=top[ix].copy();values=mass[ix].copy()
values[ix<0]=0;addr[ix<0]=0
with (root/'web.npz').open('xb')as f:np.savez(f,anchor=addr,weight=values.astype('f2'),mark=np.array(mark,'i1'),number=np.asarray(nums))
assert len(ix)==25147
# Whole SemCor stream. Retain context separately for held-sense and ablation diagnostics.
u=np.load(A/'ed_v900_dec17/split.npz')
o=u['offsets'][32229:];x=u['ids'][o[0]:];o=o-o[0]
family=q['address'][x]
ctx=packet(q,family,o,guard)
ix=np.arange(len(x))
assert np.array_equal(ctx[:o[20]],packet(q,family[:o[20]],o[:21],guard))
codes=[];probs=[]
for i in range(0,len(x),1024):
    guard()
    a,b,c=compose(q,family[i:i+1024],ctx[i:i+1024])
    k=np.argpartition(-c,23,axis=1)[:,:24]
    mass=np.take_along_axis(c,k,axis=1)
    codes.append(k.astype('i2'));probs.append(mass.astype('f2'))
with (root/'natural.npz').open('xb')as f:np.savez(f,context=ctx,code=np.concatenate(codes),mass=np.concatenate(probs))
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=4,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
