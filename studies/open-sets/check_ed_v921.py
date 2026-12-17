"""V921. Membership rollout on author-created contrasts only."""
import sys,os,time,math,hashlib,json,shutil,argparse
from pathlib import Path
from ed_memory_v576 import Watch
w=Watch();w.check(True)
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
    w.check()
    assert __debug__ and time.monotonic()-start<75 and shutil.disk_usage('.').free>110*2**30 and not (root/'cpu_preflight_owned/STOP').exists()
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==40 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

from open_sets_ed_v921 import OpenSets
import torch
torch.set_num_threads(2)
r=OpenSets('research/artifacts')
pairs={
'order':['The nurse took the order from the doctor.','The waiter brought the order to the table.','Please order the forms today.','Put the files in order before noon.'],
'light':['She switched on the light beside her desk.','The room filled with light after sunrise.','The case was light enough for a child to carry.','Can you light the stove now?'],
'head':['The head of the department called a meeting.','I hit my head on the shelf.','She turned her head to look outside.','They will head north in the morning.'],
'see':['I see the lake from the window.','I see why the bridge was closed.','I see my doctor every week.','I see the mountains from the balcony.']}
result=[]
for w0,lines in pairs.items():
    for s in lines:
        items=[v for v in r.stream(s,guard) if v['word']==w0]
        assert len(items)==1
        item=items[0]
        assert abs(sum(item['subsets'].values())-1)<1.e-5 and abs(sum(item['local'])-1)<1.e-5
        result.append(dict(text=s,**item))
joined=[v for v in r.stream(' '.join(v['text']for v in result),guard)if v['word']in pairs]
assert len(joined)==len(result) and all(v=={k:s for k,s in u.items()if k!='text'}for u,v in zip(result,joined))
calls=r.calls
assert calls==32
with (root/'examples.json').open('x')as f:json.dump(result,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=torch.cuda.is_initialized(),calls=calls,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
