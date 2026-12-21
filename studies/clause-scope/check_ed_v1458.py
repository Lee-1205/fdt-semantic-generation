"""V1458. Separate new LinES development text from labels and deduplicate against EWT."""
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
space=[]
def guard():
    watch.check()
    free=shutil.disk_usage('.').free
    assert __debug__
    assert free>105*2**30+5*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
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

# Short workers wait for explicit identity capture before sampling data.
for _ in range(100):
    guard()
    status=json.loads((root/'cpu_preflight_owned/state.json').read_text(encoding='utf-8-sig'))
    if status.get('actual',{}).get('identity_verified') and status['actual']['ProcessId']==os.getpid():break
    time.sleep(.05)
else:raise RuntimeError('no verified identity')



calls=0;solves=0
def tick(n=1,solve=0):
    global calls,solves
    guard();calls+=n;solves+=solve
    assert calls<=plan['max_calls'] and solves<=plan['solve_cap']
import re
from pathlib import Path
base=Path('research/artifacts/ed_lines_r217_dec21')
for k,digest in {"LICENSE.txt":"93e2e7de973887c0e8d0bdf42646f5891ad5ffb1","en_lines-ud-dev.conllu":"f297b9c57dbf5071a69b1c8b51c07d521904a23e","README.txt":"24087cf93110b0bd9b817039ff956193beff8242"}.items():
    raw=(base/k).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==digest
# Only decode token forms and document identifiers, no annotation columns.
pool=[read(1093,'train_words'),read(1093,'dev_words'),read(1121,'words')]
blocked=set(tuple(w.lower()for w in row)for p in pool for row in p)
seen=set();dups=collisions=0;lines=[];ids=[]
for block in (base/'en_lines-ud-dev.conllu').read_text(encoding='utf8').split('\n\n'):
    if not block.strip():continue
    ident=re.search('^# sent_id = (.+)$',block,re.M)[1]
    words=[z.split('\t',2)[1]for z in block.splitlines()if z.split('\t',1)[0].isdigit()]
    assert words and ident.startswith('en_lines-ud-dev-')
    norm=tuple(w.lower()for w in words)
    if norm in blocked:collisions+=1;continue
    if norm in seen:dups+=1;continue
    seen.add(norm);lines.append(words);ids.append(ident)
assert len(ids)==len(set(ids)) and max(map(len,lines))<512
record('ids',ids);record('source',lines)
record('summary',dict(n=len(lines),tokens=sum(map(len,lines)),max_tokens=max(map(len,lines)),self_duplicates=dups,
     ewt_collisions=collisions,doc_count=len(set(s.rsplit('-',1)[0]for s in ids)),
     attribution='Lars Ahrenberg and UD English LinES, r2.17. Local non-commercial evaluation only. Extracted integer token forms, removed duplicate rows and exact lowercase EWT collisions. LICENSE.txt and README.txt retained.',
     split='dev only',metric='All explicit immediate marker and ccomp arcs with attached matrix nsubj and child VERB with one subject and object. No filtering by predicted events, length or vocabulary.'))
tick(2)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
