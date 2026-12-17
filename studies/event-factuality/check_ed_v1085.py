"""V1085. Contextual posterior interventions on serve across inflections. No test label supplied."""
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
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==2 and plan['solve_cap']==0
for f,h in plan['files'].items():guard();assert sha(f)==h
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

from scope_inputs_ed_v1034 import encode
A=Path('research/artifacts')
def read(i,s):return (A/('ed_v%d_dec17'%i)/s)
def load(i,s):return dict(np.load(read(i,s+'.npz')))
lookup={q:i for i,q in enumerate(json.loads(read(900,'keys.json').read_bytes())['vocab'])}
t=load(998,'memory2489');g=load(942,'definition');d=load(1005,'domain');b=load(1008,'basis')

from data_ed_v779 import tokenizer
import torch
torch.set_num_threads(2)
codec=tokenizer()


# Diagnostics observe posteriors before projection, without changing the encoder input.
from contexts_ed_v998 import local,vote
from field_ed_v1005 import combine
from carrier_ed_v1008 import xfer
import re
lines=json.loads(read(1073,'sentences.json').read_bytes())+json.loads(read(993,'test_inputs.json').read_bytes())+["She will serve her sentence.","They must serve the full sentence.","The prisoner must serve another five years.","He may serve a long sentence.","She will serve time after the trial.","He has to serve his sentence in jail.","She had to serve years in prison.","They will serve the last month behind bars.","They must serve the ball again.","The player had to serve first.","She will serve to my backhand.","It was her turn to serve in tennis.","He can serve over the net.","The coach asked him to serve an ace.","They serve at match point.","She will serve to win the set.","He will serve rice with dinner.","They will serve a hot meal.","We serve tea in the morning.","They serve bread and soup.","She will serve lunch to her guests.","They serve dinner at the hotel.","We serve coffee after lunch.","They serve fresh food here.","They will serve abroad in the army.","He will serve on active duty.","She may serve in the navy.","They will serve in a military unit.","I must serve with the troops.","She can serve in the armed forces.","They serve in the national guard.","They serve in the army during the war.","The table can serve as a desk.","The house will serve as a school.","This can serve as a warning.","The box will serve as a chair.","This will serve as an example.","The room can serve as an office.","These will serve as a model.","The school will serve as a hospital."]
assert len(lines)==len(set(lines))==84
co=load(1084,'co')
T=np.load(read(1034,'bpe.npy'))
u=[re.findall(r"[A-Za-z]+|[^\sA-Za-z]",s.lower())for s in lines]
x=np.array([lookup[w]for row in u for w in row])
o=np.r_[0,np.cumsum(list(map(len,u)))]
idx=np.arange(len(x));at=np.flatnonzero(np.isin(x,[lookup[w]for w in 'serve serves served serving'.split()]))
assert len(at)==len(lines)
def query():
    z=local(x,o,idx,t['lex'],t['w'],guard)
    counts=np.diff(g['ext'])[x];ptr=np.r_[0,np.cumsum(counts)]
    site=np.repeat(idx,counts)
    h=g['more'][g['ext'][x[site]]+np.arange(len(site))-ptr[site]]
    cond={}
    for k in [0,2,8]:
        fit=t['fit%d'%k];n=t['count%d'%k]
        post=vote(z,ptr,h,np.sqrt(.25+n[h]).astype('f'),fit,n,guard)
        cond['local%d'%k]=post
    v=combine(x,o,ptr,h,post,d['normal_emb'],d['normal_key'],guard)
    cond['actual']=v
    groups=xfer(b['graph'],b['usage'],h,ptr,v,guard)
    assert np.allclose(np.bincount(site,weights=v,minlength=len(x)),counts>0,atol=2.e-6)

    return [v[ptr[i]:ptr[i+1]] for i in at],[h[ptr[i]:ptr[i+1]]for i in at],groups[at],ptr,h,v
prob,cands,groups,ptr,h,v=query()
y=encode(lines,lookup,t,g,d,b,guard,codec,T)
assert np.array_equal(y,encode(lines[::-1],lookup,t,g,d,b,guard,codec,T)[::-1])
features=y[np.arange(len(lines)),at-o[:-1]].astype('f')
assert np.allclose(groups.astype('e'),features[:,96:384])
from grammar_ed_v966 import posterior
answers=[]
for label in ('frozen','lesson','weak','both','shift'):
    inc={'frozen':co['direct']*0,'lesson':co['direct'],'weak':co['extra'],'both':co['direct']+co['extra'],'shift':co['shuffled']}[label]
    delta=np.zeros_like(v)
    for i,j in enumerate(at):
        others=set(x[max(o[i],j-5):min(o[i+1],j+6)].tolist())-{x[j]}
        if not others:continue
        supports=inc[list(others)].max(0)
        for target,value in zip(co['h'],supports):
            delta[ptr[j]:ptr[j+1]]+=1.5*value*(cands[i]==target)
    pred=posterior(np.repeat(idx,np.diff(ptr)),np.log(np.maximum(1.e-27,v))+delta,len(x))
    z=xfer(b['graph'],b['usage'],h,ptr,pred,guard)[at]
    assert np.isfinite(z).all()
    if label=='frozen':assert np.allclose(z,groups,atol=1.e-6)
    answers.append(dict(label=label,votes=[pred[ptr[j]:ptr[j+1]].tolist()for j in at],norm=np.linalg.norm(z-groups,axis=1).tolist()))
with (root/'outputs.json').open('x')as f:json.dump(dict(lines=lines,candidates=[k.tolist()for k in cands],answers=answers),f)
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=2,solves=0,updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
