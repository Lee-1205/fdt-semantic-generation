"""V887. Independent evaluation after decoding. Inputs and labeling are restricted to scoring here."""
import sys,os,time,hashlib,shutil,json
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
from ed_memory_v576 import Watch
w=Watch();w.check(True);start=time.monotonic()
import numpy as np
def read(f):return json.loads(f.read_bytes().decode('utf-8-sig'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def guard():
    w.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>110*2**30
def D(i):return Path('runs/ed_v%d_dec16'%i)
out=Path('../outputs/FDT_TRANSFER_CONTRAST_20261216_evidence')
assert sha(out/'metrics.json')=='670090ac71bfb252362a4cfadabe5d6f96c39cb88834d86974250e2929603e4c'
assert sha(out/'decisions.json')=='8fd58864bb0ec4198a8b3186cdfd8a20ad4a15bd584e6b39178ed533475990e3'
for i,digest in [(882,'b6e25e6742e7e0fb53bcd51c2040cbd867a56a43c4d53615a474c9e12f17dfa7'),(872,'fdb14d7f5e3c8fd9b137fdcfa13b16a52e2ec8f073ed7e5f616f20ff05fedec6'),(886,'498abd4f2e09c88b7fbc3a6a85456f78635e1b10919d58d69f599a5d51dd7354')]:
    t=D(i)
    assert sha(t/'result.json')==digest and sha(t/'plan.json')==read(t/'result.json')['plan_SHA']
    native=read(t/'root_terminal_native.json')
    status=read(t/'final_status.json')
    assert native['ownerExit']==0 and len(native['seen'])==4 and not native['remaining']
    assert status['status']=='COMPLETE' and status['exit']['all_owned_processes_gone'] and status['exit_code']==0
    for name,h in read(t/'result.json')['exports'].items():
        assert sha(t/name)==h
    guard()
z=dict(np.load(D(886)/'effects.npz'))
m=read(out/'metrics.json')
raw=read(out/'decisions.json')
data={};err={};selfcheck={}
for tag,i in [('web',882),('long',872)]:
    d=D(i);p=read(d/'plan.json')
    assert all(sha(Path(f))==p['files'][f] for f in p['sources'])
    a=sum([read(Path(f))for f in p['sources']],[])
    ids=np.concatenate(a)
    x=np.load(d/'features.npz');ix=x['ix'];wt=x['wt'];off=x['offsets']
    assert np.array_equal(off,np.cumsum([0]+list(map(len,a))))
    full=x['emitted']if i==882 else z['long_unscoped']
    base=(full!=ids)
    other=z[tag+'_peer']
    selfmass=z[tag+'_self']
    saved=0;segments=0
    for j,(l,r)in enumerate(zip(off[:-1],off[1:])):
        if j%50==0:guard()
        a0=ix[l:r];b0=wt[l:r].astype(float)
        totals=np.bincount(a0.reshape(-1),weights=b0.reshape(-1),minlength=1024)
        assert np.allclose(selfmass[l:r],(b0*b0/np.maximum(totals[a0],1e-6)).sum(1),atol=1e-6)
        for k in np.flatnonzero(base[l:r]):
            c=np.zeros(1024)
            c[a0[k]]=b0[k]/np.maximum(totals[a0[k]],1e-6)
            overlap=(b0*c[a0]).sum(1)
            overlap[k]=0
            assert np.isclose(overlap[other[l+k]-l],overlap.max())
            if overlap.max()>0 and ids[other[l+k]]==full[l+k]:saved+=1
    selfcheck[tag]=dict(errors=int(base.sum()),matches=saved,median=float(np.median(selfmass)),error_median=float(np.median(selfmass[base]))if base.any()else None)
    modes=dict(base=full,correct=z[tag+'_correct'],rotated=z[tag+'_rotated'],mix=z[tag+'_mix'])
    if i==872:modes['scoped']=x['emitted']
    for mode,output in modes.items():
        ok=output==ids
        bad=np.flatnonzero(~ok)
        key=tag+'_'+mode
        sent=np.searchsorted(off,bad,'right')-1
        errors=[[int(j),int(b-off[j]),int(ids[b]),int(output[b])]for j,b in zip(sent,bad)]
        err[key]=errors
        data[key]=dict(tokens=len(ids),rows=len(a),errors=len(bad),damaged_rows=len(set(sent)),fixed=int((base&ok).sum()),added=int((~base&~ok).sum()),long_rows=int((np.diff(off)>169).sum()),long_errors=int((np.diff(off)[sent]>169).sum()),max_tokens=int(max(np.diff(off))))
        print(key,data[key])
    if i==882:
        assert err['web_base']==raw['errors']
        x0=read(Path('research/artifacts/ed_v881_dec16/select.json'))[2763:2827]
        original=ids[[off[i]+j for i,j in x0]]
    guard()
print(selfcheck)
results={}
true=np.array(raw['contrast'])
seq=np.arange(64)
baseline=z['swap_base_both_class'].argmax(1)
assert np.array_equal(baseline,raw['arms']['paired']['stimuli'])
assert np.array_equal(z['swap_base_both_id'],original)
for key in ['sense','word']:
    donor=seq^1 if key=='sense' else (seq+4)%64
    if key=='sense':assert np.all(original[donor]==original)
    else:assert not np.any(original[donor]==original)
    for col in ['prior','context','both']:
        name='swap_'+key+'_'+col
        pred=z[name+'_class'].argmax(1);words=z[name+'_id']
        out0=dict(original_token=int((words==original).sum()),donor_token=int((words==original[donor]).sum()),
            original_category=int((pred==true).sum()),donor_category=int((pred==true[donor]).sum()),
            changes=int((pred!=baseline).sum()),follows_prediction=int((pred==baseline[donor]).sum()),
            baseline_differs=int((baseline!=baseline[donor]).sum()),
            moved_to_other=int(((pred==baseline[donor])&(baseline!=baseline[donor])).sum()))
        print(name,out0);results[name]=out0
print(err['web_correct'][:14])

assert [data[k]['errors']for k in ('web_base','web_correct','web_rotated','web_mix','long_base','long_correct','long_scoped')]==[10,2,12,88,192,192,0]
assert err['long_base']==err['long_correct']
r=read(D(886)/'result.json')
split_errors={}
left=0
for key in ['train','inner','web','shift','gum']:
    right=left+m['splits'][key]['sentences']
    split_errors[key]={q:sum(left<=j<right for j,*_ in err['web_'+q]) for q in ['base','correct','rotated','mix']}
    assert split_errors[key]['base']==m['splits'][key]['errors']
    left=right
assert left==data['web_base']['rows']
m['decoder']=dict(results=data,swap=results,selfcheck=selfcheck,split_errors=split_errors,plan_SHA=r['plan_SHA'],calls=r['calls'],seconds=r['seconds'])
print(split_errors)
guard()
if sys.argv[1:]==['save']:
    for fn,obj in [('combined.json',m),('decoder_errors.json',err)]:
        with (out/fn).open('x') as f:json.dump(obj,f,sort_keys=True,indent=1,allow_nan=False)
        print(fn,sha(out/fn))
    guard()
