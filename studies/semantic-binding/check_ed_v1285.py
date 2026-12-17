"""V1285. Boundary repair, context removal and shuffle from the frozen encoder. No evaluation labels."""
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
    assert free>108*2**30+3*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==12 and plan['solve_cap']==0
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
from grammar_ed_v1187 import encode
from event_ed_v1115 import states,language
from lexical_ed_v1166 import lookup
from modifier_ed_v1284 import geometry,pack,design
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

g=read(1094,'grammar')
edits={(j,w):(l,a)for j,w,l,a,_,_ in read(1119,'spell')['edits']}
W=dict(load(1284,'trained'))
index={w:i for i,w in enumerate(read(1096,'roots'))}
with load(1096,'model')as f:bank={k:f[k]for k in ('D','soft','counts','lex')}
B=bank['D'];code=dict(load(1165,'codes'));stats={}
for name,id_,prefix in [('dev',1093,'dev_'),('transfer',1121,'')]:
    s=name+'_trusted_';a=dict(load(1275,s+'audit'));z=dict(load(1275,s+'packet'));q=dict(load(1275,s+'scene'))
    lines=read(id_,prefix+'words');o=a['o'];t=a['tags']
    ge,_=grammar_with_consistency(lines,t,o,g,edits,index,guard)
    tick(3)
    X=language(states(encode(lines,ge,bank,index,guard,t),B,guard))
    X[:,:192]=lookup(lines,t,ge,index,code,B,guard)
    sid,sub,v,b=a['h'].T
    ok,idx=geometry(t,o,g,v,b,sid)
    use=q['live'][:,0]
    assert (ok[use]).all() and np.array_equal(idx[use,2:],a['adj'][use][:,[0,2]])
    ix=idx[use];d=pack(X,o,ix,sid[use])
    l=z['offset'][:-1][use]
    # Preserve the actual vectors passed to D, including the frozen lexical fallback.
    supplied=np.stack([z['P'][l+1],z['P'][l+2],q['P'][use,0],q['P'][use,2]],axis=1)
    d['heads'][:,:,:241]=supplied
    res={};N=len(v)
    for mode in ('real','shuffle','zero'):
        u=d['heads'].copy();w=d['next'].copy()
        if mode!='real':
            u[:,:,241:]=np.roll(u[:,:,241:],1,0) if mode=='shuffle'else 0
            w[:,241:]=np.roll(w[:,241:],1,0) if mode=='shuffle'else 0
        tick();M=design(dict(d,heads=u,next=w))
        for k,weight in W.items():
            y=np.zeros(N)
            y[use]=M[k.removeprefix('cyclic_')]@weight
            assert np.isfinite(y).all()
            res[k+'_'+mode]=y
    assert np.allclose(res['orient_real'][use],load(1278,name)['score'][use],atol=1.e-5)
    assert np.array_equal(res['local_real'],res['local_zero'])
    # Emitting a phrase requires either an existing strict attachment, or a sufficiently
    # strong boundary score supported by the predicted dependency label and the case arc.
    h=a['adj'][:,2];p=a['adj'][:,0]
    rel=np.asarray(read(1144,'classes')['rel'])[a['rel']]
    valid=(a['parent'][p]+o[sid]==h)&(rel[p]=='case')&np.isin(np.char.partition(rel[h],':')[:,0],['nmod','obl'])
    res['adjacent']=valid&use
    for k in ('syntax','local','context','cyclic_context'):
        for m in ('real','shuffle','zero'):
            y=res[k+'_'+m]
            res[k+'_'+m+'_gate']=q['strict']|(use&valid&(y>.5))
    save(name,**res)
    stats[name]=dict(n=int(use.sum()),strong=int(res['context_real_gate'].sum()),adjacent=int((use&valid).sum()))
record('report',stats)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
