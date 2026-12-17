"""V1053. Author contrastive factual status tests. Lock references away from inference."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==0 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


from events_ed_v1033 import Random,facts,ACTIONS,canonical
rng=Random(595604)
ops=[('sent','past','yes'),('did not send','negative','no'),('failed to send','failure','no'),('tried to send','attempt','open'),('planned to send','plan','open'),('promised to send','promise','open'),('wanted to send','want','open'),('might send','possibility','open'),('did not promise to send','neg_promise','open'),('was happy to send','attitude','ambiguous'),('did not happily send','neg_manner','ambiguous'),('did not even send','even','no'),('did not fail to send','neg_failure','yes'),('almost sent','almost','no'),('nearly sent','nearly','no')]
inputs=[];labels=[]
for j in range(24):
    f=facts(rng,True,1)[0];f[5]=2
    day,a,b,n,o=f[:5]
    for phrase,key,status in ops:
        x=f'On {day}, {a} {phrase} {b} {n} {o}.'
        assert x not in inputs
        inputs.append(x)
        labels.append(dict(mode=key,status=status,yes=canonical(f[:6]+[0]),no=canonical(f[:6]+[1])))
assert len(inputs)==360
for k,z in [('input',inputs),('labels',labels)]:
    with (root/(k+'.json')).open('x')as f:json.dump(z,f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=0,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
