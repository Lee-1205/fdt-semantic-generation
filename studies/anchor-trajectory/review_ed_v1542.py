"""V1542. Re-score only saved packets and outputs. No forward calls."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>105*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_ANCHOR_TRAJECTORY_20261221_evidence')
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np


def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    b=json.dumps(val,allow_nan=False,indent=1,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist())
    with (E/(name+'.json')).open('x',encoding='utf8')as f:f.write(b)
checks={};seen={}
for i in range(1534,1542):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and (i==1535 or f['exit']['proxy_exit_code']==0)
    p=ob(i,'proposal')
    if i==1535:
        assert f['status']=='STOPPED' and 'AssertionError' in (art(i)/'cpu_preflight_owned/stderr.log').read_text()
        assert f['exit']['all_owned_processes_gone'] and f['exit']['proxy_exit_code']!=0
        checks[i]=dict(stopped=True,gone=True,plan=sha(art(i)/'proposal.json'),log=sha(art(i)/'cpu_preflight_owned/stderr.log'))
        continue
    assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    if i in (1536,1537,1538,1539):
        assert not any(k.endswith(('audit.json','split.npz','conllu'))for k in p['files'])
    if i==1538:assert not any(k.endswith(('source.json','words.json','_audit.npz','states.npz','links.npz')) for k in p['files'])
    if i==1539:assert not any(k.endswith(('source.json','words.json','roots.json','keys.json'))for k in p['files'])
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))



def events():
    guard()
    lines=ob(1534,'source');labels=list(map(tuple,ob(1534,'audit')))
    lookup={k:i for i,k in enumerate(labels)}
    assert len(lines)==len(labels)==len(lookup)==192
    s=ar(1536,'states');x=ar(1536,'panel');d=ar(1537,'panel');h=ar(1537,'edge');y=ob(1538,'output')
    j=ar(1536,'links');rows=j['rows'][j['select']]
    assert np.array_equal(rows,ar(1537,'panel_audit')['rows'])
    assert np.array_equal(rows[:,0],s['o'][:-1])
    assert h['active'].all() and not d['trailing'].any() and not d['temporal'].any()
    count=Counter()
    targets=[' '.join(row[:-1]).lower() for row in lines]
    for i,(b,v,rev,neg,n,t) in enumerate(labels):
        row=lines[i];prefix=' '.join(row[:-4]).lower()
        assert row[-2]==['yesterday','today'][t] and row[-6]==['three','seven'][n]
        assert ('not'in row)==bool(neg) and int(v==2)==h['perspective'][i]
        assert row[-4]==('to' if v==2 else 'from')
        inv=lookup[b,v,1-rev,neg,n,t]
        other=lookup[b,v,rev,neg,n,1-t]
        assert np.array_equal(h['path'][i,:,:192],h['path'][inv,::-1,:192])
        assert all(np.array_equal(vv[i],vv[other]) for vv in d.values() if len(vv))
        assert not np.array_equal(h['time'][i],h['time'][other])
        for k,actual,gold in [('before_prefix',y['normal'][i]['text'],prefix),('before_sentence',y['normal'][i]['text'],targets[i]),('after_sentence',y['full'][i],targets[i]),('role_reversal',y['swap'][i],targets[inv]),('remove_time',y['drop_time'][i],' '.join(row[:-2]).lower())]:
            count[k]+=int(actual==gold)
            if k!='before_sentence':
                assert (actual==gold if d['core'][i,0,:192].any()else actual is None)
        assert (not d['core'][i,0,:192].any())==(row[0]=='Emily')
        assert y['drop_source'][i] is y['drop_destination'][i] is None
        count['no_output']+=y['full'][i] is None
    assert count['before_sentence']==0
    # Same event vs reversed transfer, matching the alternative verb and all other factors.
    # Only use positive forms in converse comparison. No learned cross-view adapter.
    u=rows[:,4];r=rows[:,5];party=rows[:,3]
    def unit(a):return a/np.maximum(1e-10,np.linalg.norm(a,axis=1,keepdims=True))
    metrics={}
    def score(name,F):
        cond={}
        F=unit(F.astype('d'))
        for kind,vs in [('synonymous',[(0,1)]),('converse',[(0,2),(1,2)])]:
            delta=[]
            for (b,v,rev,neg,n,t),i in lookup.items():
                if neg or (v,1 if kind=='synonymous' else 2)not in vs:continue
                alt=1 if kind=='synonymous' else 2
                same=lookup[b,alt,rev,neg,n,t];different=lookup[b,alt,1-rev,neg,n,t]
                assert lines[i][3]==lines[same if kind=='synonymous' else different][3]
                delta.append(float(F[i]@(F[same]-F[different])))
            a=np.array(delta)
            cond[kind]=dict(n=len(a),correct=int((a>1e-7).sum()),wrong=int((a< -1e-7).sum()),ties=int((abs(a)<=1e-7).sum()),margin=float(a.mean()))
        metrics[name]=cond
    for key,Z in [('P',s['P']),('C',s['C']),('H',x['hidden']),('residual',s['res'])]:
        score(key+'_verb',Z[u])
        score(key+'_ordered_roles',np.column_stack([Z[party],Z[u],Z[r],Z[r+2]]))
        score(key+'_mean',np.stack([Z[i:j].mean(0,dtype='d') for i,j in zip(s['o'][:-1],s['o'][1:])]))
    score('current_core',d['core'][:,3:,:192].reshape(192,-1))
    score('explicit_path',h['path'][:,:,:192].reshape(192,-1))
    score('explicit_path_with_verb',np.column_stack([h['path'][:,:,:192].reshape(192,-1),d['core'][:,4,:192]]))
    # The two roles alone cannot distinguish different transactions with identical actors.
    return dict(counts=dict(count),views=metrics,total=len(lines),lexical_frames=4)
summary=dict(events=events())

q=ar(1096,'model');r=ar(1539,'replay');s=ar(1540,'series');t=ar(1541,'effects')
assert np.array_equal(q['D'],r['D'][-1]) and np.array_equal(q['history'],r['history'])
assert q['D'].shape==(1024,192) and r['D'].shape==(9,1024,192)
assert np.array_equal(q['D'],ar(1113,'bank')['B'])
assert np.isfinite(r['D']).all() and np.all(np.diff(r['history'][:,0])<0)
curves=ob(1540,'results');geom=ob(1541,'geometry')
assert curves['points'][-1]['all']==ob(1362,'anchors')['prior']['all']
assert s['word'].shape==(9,328) and np.all(~q['train'][s['query']]) and len(np.unique(s['query']))==328
assert np.array_equal(s['word'][-1]*10,t['top24'])
for name,val in t.items():assert abs(val.mean()/10-geom[name][0])<1e-9
for i,row in enumerate(curves['points']):
    for key in ['nearest','anchor']:
        assert len(s[key][i])==500
        val=s[key][i,0]
        avg=s[key][i,1:].mean()
        if key=='nearest':
            assert abs(val-s['word'][i].mean())<1e-12
            assert abs(val-row['held_top10']['observed'])<1e-12
        else:assert abs(val-row['all']['hit'])<1e-12
for key in ['nearest','anchor']:
    for name,i in [('total',0),('late',4),('last',7)]:
        delta=s[key][-1]-s[key][i]
        c=curves['comparison'][key][name]
        assert abs(delta[0]-c['observed'])<1e-10 and c['p']==(np.count_nonzero(delta[1:]>=delta[0])+1)/500
def moves(x):
    return [int((x>0).sum()),int((x==0).sum()),int((x<0).sum())]
summary.update(trajectory=curves,query_moves={i:moves(s['word'][8]-s['word'][i])for i in [0,4,7]},
               objective=r['history'][:,0].tolist(),geometry=geom,prev_basis_unchanged=True,
               top24_vs_source=moves(t['top24']-t['source']),held=328)
reports=[q['report']for i,q in checks.items()if 'report'in q and i>=1415]
stats=dict(completed=len(reports),stops=[i for i,q in checks.items()if q.get('stopped')],unlaunched=[],
    seconds=sum(r['seconds'] for r in reports),peak=max(r['peak']for r in reports),
    min_free=min(r['min_free']for r in reports),calls=sum(r['calls']for r in reports),
    solves=sum(r['solves']for r in reports),neural_updates=sum(r['updates']for r in reports),all_gone=all(q['gone']for q in checks.values()))
assert stats['all_gone'] and not any(r['CUDA_initialized'] for r in reports)
assert len(checks)==8
guard()
E.mkdir(exist_ok=False)
write('scores',summary);write('verification',checks)
write('verified',dict(files={k:sha(E/(k+'.json'))for k in ['scores','verification']},inputs=len(seen),
    cpu=stats,script=sha(__file__),tree_checkpoint=sha('runs/ed_v1146_dec17/tree_1932.pt')))
print(json.dumps(stats))
print('read only review passed')
