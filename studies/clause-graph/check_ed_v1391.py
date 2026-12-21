"""V1391. Compose clause links, preserve conjunction choice and test genuine transfer to new participants and predicates."""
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
    assert free>105*2**30+105*2**20,('disk',free)
    assert time.monotonic()-start<75,('time',time.monotonic()-start)
    assert not (root/'cpu_preflight_owned/STOP').exists(),'external stop'
    space.append(free)
assert plan['authorized']==False and root.resolve()==Path(args.plan).resolve().parent and plan['max_calls']==210 and plan['solve_cap']==0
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
from lexical_ed_v1166 import lookup,boundaries
from residual_ed_v1165 import project
from event_ed_v1115 import states,language
from pool_ed_v1139 import family
from packet_ed_v1150 import packets
from read_ed_v1147 import binding
from order_ed_v1155 import encode_modes,polarity
from model_ed_v1146 import Binding,predict
import torch
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(1158)
torch.use_deterministic_algorithms(True)
f=Path('runs/ed_v1146_dec17/tree_1932.pt')
assert sha(f)=='f74d6c11f8e54a0b326bdb5386a2dbfd5e987e4347618507edb5eba43554b048'
state=torch.load(f,weights_only=True,map_location='cpu')
assert state['cursor']==1932 and state['arm']=='tree'
net=Binding('tree').eval().requires_grad_(False)
net.load_state_dict(state['model'],strict=True)

g=read(1094,'grammar');index={w:i for i,w in enumerate(read(1096,'roots'))}

from grammar_ed_v1187 import correct,make
with load(1096,'model')as f:bank={k:f[k] for k in ('D','soft','counts','lex')}
assert np.array_equal(bank['D'],load(1113,'bank')['B'])

from unambiguous_ed_v1387 import compare,neg_scope
from semantic_ed_v1219 import retag
from evidence_ed_v1204 import revised
from morph_ed_v1094 import propose
def number(lines,t,o):
    labels=g['tags'];y=t.copy()
    for i,line in enumerate(lines):
        if i%200==0:guard()
        for j,x in enumerate(line):
            k=o[i]+j
            if j==0 or labels[t[k-1]]!='CD' or labels[t[k]]not in ('NN','NNP','JJ','NNPS'):continue
            if not x.islower() or not x.isalpha() or not x.endswith('s') or x in g['seen']:continue
            w=propose(x,'NNS',g)
            if w!=x and w in index and 'n'in g['known'].get(w,[]):y[k]=labels.index('NNS')
    return y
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
base_grammar=g
edits={(j,w):(l,a)for j,w,l,a,_,_ in read(1119,'spell')['edits']}
models=dict(load(1205,'models'))
from nominal_ed_v1270 import nominal
stats={}
def emit(k,**kw):
    guard()
    if k.endswith('_scores'):stats[name+'_proposed']=int((kw['old']>=np.log(3)).sum())
    if k.endswith('_scene'):
        stats[name]=dict(events=len(kw['live']),attached=int(kw['live'][:,0].sum()),strict=int(kw['strict'].sum()))
    with (root/(k+'.npz')).open('xb')as f:np.savez_compressed(f,**kw)
from frame_ed_v1275 import frame

from auxiliary_ed_v1317 import flat
from negator_ed_v1320 import parse
def normalize(line):
    y=line.copy()
    for j in range(1,len(line)):
        v=flat(line[j]);u=flat(line[j-1])
        if u not in ('i','we','you','they','he','it','she'):continue
        if v=="'ll":y[j]='will'
        if v=="'m"and u=='i':y[j]='am'
        if v=="'re"and u in ('you','we','they'):y[j]='are'
        if v=="'ve"and u in ('i','you','we','they'):y[j]='have'
    return y
def pack(arm_name,raw,early,repair_form=True,frame_floor=True):
    global name,g
    name=arm_name;g=base_grammar
    lines=[normalize(line)for line in raw] if early else raw
    o=np.r_[0,np.cumsum(list(map(len,lines)))]
    tick(4)
    tags1,_=correct(lines,g,bank,index,dict(load(1185,'mapping')),guard)
    _,tg=revised(lines,g,tags1,guard)
    saved=number(lines,retag(lines,tg,o,g,guard),o)
    base,pre=nominal(lines,o,saved,g,guard)
    next_tags,hits=frame(lines,o,base,g,guard,True,True)
    from extended_ed_v1289 import nominal_head
    current=nominal_head(lines,o,next_tags,g)
    from span_ed_v1294 import reconcile
    final,override=reconcile(lines,o,current,g,guard)
    from inflect_ed_v1336 import repair
    final,rules,diag=repair(lines,o,final,g,index,edits,guard)
    from correlative_ed_v1387 import split,link
    from local_ed_v1374 import refine
    if repair_form:
        # Recover a high-frequency cardinal tag before a plural if both
        # were taken as proper nouns. Require independent root evidence.
        cd=g['tags'].index('CD')
        for row,line in enumerate(lines):
            if not row%256:guard()
            for j,(w,nxt) in enumerate(zip(line,line[1:])):
                if not (w.islower() and w.isalpha() and nxt.islower() and nxt.endswith('s')):continue
                prior=g['seen'].get(w)
                if prior and prior[cd]>=.75*sum(prior):
                    stem=propose(nxt,'NNS',g)
                    if stem in index and 'n'in g['known'].get(stem,[]) and stem!=nxt:
                        final[o[row]+j]=cd
        final=refine(lines,o,final,g,index,guard)
    from finite_ed_v1385 import finite_candidate
    alt=finite_candidate(lines,o,final,g,index,guard)
    stats[name+'_n_reparsed']=int((final!=alt).sum())
    final=alt
    tick(2)
    lines,info,V=split(lines,o,g,bank,index,final,dict(load(1369,'detector')),guard,read(1374,'gate')['floor']if frame_floor else -99.)
    o=info['cut']
    assert np.array_equal(np.diff(o),list(map(len,lines))) and o[-1]==len(final)
    stats[name+'_diag']=diag
    stats[name+'_override']=override
    for fixed in [final]:
        g,changed=grammar_with_consistency(lines,fixed,o,base_grammar,edits,index,guard)
        g=dict(g,forms={**g['forms'],**rules})
        tick(10);startcall=calls
        _,nc=compare(name,['trusted'],models,emit,lines,fixed,net,g,index,bank,load,read,guard,tick)
        assert nc==calls-startcall
        stats[name].update(neural_batches=nc,changed=len(changed),candidate_edits=hits,nominal=pre)
    a=dict(np.load(root/(name+'_trusted_audit.npz'),allow_pickle=False))
    z=dict(np.load(root/(name+'_trusted_packet.npz'),allow_pickle=False))
    assert np.array_equal(a['o'],info['cut'])
    links,used=link(info,a,V)
    save(name+'_edges',**links)
    from coord_ed_v1390 import coordinate
    tick(2);save(name+'_coordinate',**coordinate(lines,fixed,g,bank,index,info,a,load,read,guard))
    save(name+'_routing',**info,used=used)
    # Late composition uses canonical tokens if routing was canonicalized.
    tick(2);result,sty=parse(z,a,lines,load,read,guard)
    if early:
        short=np.array([flat(x).startswith("'")for row in raw for x in row])
        sty['short']=short[a['site']]&np.isin(z['kind'],[13,14])
    save(name+'_operator',level=neg_scope(result,a))
    from support_ed_v1299 import select
    scene=dict(np.load(root/(name+'_trusted_scene.npz'),allow_pickle=False))
    save(name+'_accept',**select(a,scene,read(1144,'classes')['rel']))
    save(name+'_semantic',**result);save(name+'_style',**sty)
    stats[name]['short']=int(sty['short'].sum())
    stats[name]['edited']=int((final!=current).sum())

pack('first',read(1365,'source'),False)
pack('second',read(1381,'source'),False)
pack('third',read(1389,'source'),False)
assert not torch.cuda.is_initialized()and all(torch.equal(v,state['model'][k])for k,v in net.state_dict().items())
record('report',stats)
assert sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<plan['output_mib']*2**20
assert solves==plan['solve_cap'] and calls>0
guard()
print('CPU_PREFLIGHT_REPORT '+json.dumps(dict(plan_SHA=sha(args.plan),read_only=True,repeat=True,frozen=True,full_shapes=True,CUDA_initialized=False,calls=calls,solves=solves,min_free=min(space),peak=watch.stats["max_peak_private"],updates=0,seconds=time.monotonic()-start)))
print('CPU_PREFLIGHT_PASS')
