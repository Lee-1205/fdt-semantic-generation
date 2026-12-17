"""V1028. Post-run independent score and audit. No inference. Run only once in the local research root."""
import sys,time,os,hashlib,json,shutil
from pathlib import Path
from ed_memory_v576 import Watch
start=time.monotonic()
watch=Watch();watch.check(True)
def guard():
    watch.check()
    assert __debug__ and time.monotonic()-start<80 and shutil.disk_usage('.').free>110*2**30
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def read(f):return json.loads(Path(f).read_text('utf-8-sig'))
def art(k):return Path('research/artifacts/ed_v'+str(k)+'_dec17')
E=Path('../outputs/FDT_REPORT_POLARITY_20261217_evidence')
import numpy as np
keys=list(map(str,range(1022,1028)))
fail={'1019'}
audit={}
for num in keys:
    q=art(num);guard()
    row=dict(files={p.name:sha(p)for p in q.iterdir()if p.is_file()})
    if num not in ['993','1001','1002']:
        t=q/'cpu_preflight_owned/final_status.json';a=read(t)
        assert a['actual']['identity_verified']and a['exit']['all_owned_processes_gone']and a['launches']==1
        assert a['status']==('STOPPED'if num in fail else 'CPU_PREFLIGHT_PASS')
        plan=read(q/'proposal.json')
        assert plan['authorized']==False
        for path,d in plan['files'].items():
            guard();assert sha(path)==d
        if num not in fail:
            assert a['worker_exit_code']==0 and a['report']['plan_SHA']==row['files']['proposal.json']
            if num in ('1019','1024'):assert a['report']['calls']['probe']==plan['preflight_max_calls']
            else:assert a['report']['updates']==0 and a['report']['calls']==plan['max_calls']
        if num in ('1022','1023','1024','1025','1026','1027'):
            assert not any(Path(p).name in {'fit.json','references.json','reports_ed_v1017.py'}for p in plan['files'])
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row

for n in ['1024']:
    d=Path('runs/ed_v'+n+'_dec17')
    nat=read(d/'root_terminal_native.json')
    t=read(d/'final_status.json');q=read(d/'result.json')
    assert nat['sha']==q['plan_SHA']==sha(d/'plan.json') and len(nat['seen'])==4
    assert nat['ownerExit']==t['exit_code']==0 and not nat['remaining'] and t['exit']['all_owned_processes_gone']
    assert t['status']=='COMPLETE'and t['launches']==1 and t['actual']['identity_verified']
    assert read(d/'progress.json')['phase']=='terminal' and read(d/'latest.json')['updates']==q['updates']
    for k,h in q['exports'].items():guard();assert sha(d/k)==h
    audit[n]['gpu']=dict(plan=q['plan_SHA'],terminal=sha(d/'final_status.json'),result=sha(d/'result.json'),native=sha(d/'root_terminal_native.json'),all_gone=True)
import torch
torch.set_num_threads(2)
from shard_ed_v747 import state_sha
from collections import Counter
q0=art(1017)
ref=read(q0/'references.json')
vocab=read(q0/'vocab.json')
order=torch.tensor(np.load(q0/'order.npz')['order']).long()
assert all(torch.equal(torch.sort(row).values,torch.arange(8192))for row in order)
assert len(ref)==11
def decode(u):
    eos=vocab.index('<eos>') if False else len(vocab)-1
    v=u.tolist()
    return ' '.join(vocab[j]for j in v[:v.index(eos) if eos in v else len(v)]),eos in v
def save(name,data):
    with (E/name).open('x',encoding='utf-8')as f:json.dump(data,f,sort_keys=True,indent=1)
E.mkdir(exist_ok=False)
results={};brief={};flags={}
for arm in ['narrow','broad']:
    for step in [192,768]:
        guard()
        k=arm+'_'+str(step)+'.pt'
        s=torch.load(d/k,map_location='cpu',weights_only=True)
        assert s['arm']==arm and s['step']==s['cursor']==len(s['history'])==step and s['epoch']==step//64
        assert s['rows']==step*128 and torch.equal(s['order'],order)
        assert s['frozen']==q['frozen'] and s['plan']==q['plan_SHA']
        assert s['scaler']is None and s['accum']==0 and len(s['gpu']) and len(s['numpy'])==5 and len(s['python'])==3 and len(s['cpu'])
        assert len(s['optimizer']['state'])==len(s['ownership'][0])==len(s['model'])and all(int(st['step'])==step for st in s['optimizer']['state'].values())
        assert all(torch.isfinite(t).all() for t in s['model'].values())
        audit['1024']['gpu'][k]=dict(file=q['exports'][k],state=state_sha(s),rows=s['rows'])
    guard()
    rows={};measures={};flags[arm]={}
    pack=dict(np.load(d/(arm+'.npz')))
    for key,a in pack.items():
        if not key.endswith('_tokens'):continue
        mode=key[:-7]
        target=mode if mode in ref else mode[5:] if mode.startswith('edit_') else 'clues'
        rs=ref[target];assert a.shape==(512,20)
        z=[decode(x)for x in a]
        hit=np.array([eos and seq==r['y']for (seq,eos),r in zip(z,rs)])
        flags[arm][mode]=hit
        rows[mode]=[dict(y=t[0],eos=t[1],ok=bool(p))for t,p in zip(z,hit)]
        record=dict(exact=int(hit.sum()),eos=sum(int(t[1])for t in z))
        if mode+'_topic'in pack:
            topic=np.argmax(pack[mode+'_topic'],1)
            pol=np.argmax(pack[mode+'_pol'],1)
            loc=pack[mode+'_role']
            true=np.array([r['facts'][-2:]for r in rs])
            mark=np.array([r['marks']for r in rs])
            role=(loc==mark)
            heads=(topic==true[:,0])&(pol==true[:,1])&role.all(1)
            record.update(roles=role.sum(0).tolist(),pol=int(sum(pol==true[:,1])),topic=int(sum(topic==true[:,0])),joint=int(heads.sum()),joint_missed_output=int((heads&~hit).sum()),reversed=int((loc[:,1:3]==mark[:,[2,1]]).all(1).sum()),bytopic=np.bincount(true[:,0],weights=hit).astype(int).tolist(),confusion=np.bincount(true[:,0]*4+topic,minlength=16).reshape(4,4).tolist(),bymode={str(m):int(sum(p for r,p in zip(rs,hit)if r['mode']==m))for m in sorted(set(r['mode']for r in rs))})
        measures[mode]=record
    guard()
    for mode in ['swap','sense','day','count','neg','passive','edit_swap','edit_sense','edit_day','edit_count','edit_neg']:
        measures[mode].update(both_correct=int((flags[arm]['clues']&flags[arm][mode]).sum()),same=sum(x['y']==y['y']for x,y in zip(rows['clues'],rows[mode])))
    save(arm+'_decoded.json',rows)
    results[arm]=measures
    brief[arm]={k:[v.get('topic'),v.get('joint'),v['exact'],v.get('both_correct')]for k,v in measures.items()}
guard()
for key in ['names','clues','syntax','both']:
    narrow,broad=[v[key]for v in flags.values()]
    refs=ref[key]
    cue=np.array([x['cue']*4+x['facts'][-2]for x in refs])
    diffs=np.array([(broad[cue==i]*1.-narrow[cue==i]).mean()for i in sorted(set(cue))])
    rng=np.random.default_rng(1028)
    interval=np.quantile(rng.choice(diffs,(5000,len(diffs)),replace=True).mean(1),[.025,.975])
    results[key+'_contrast']=dict(gained=int(sum(broad&~narrow)),lost=int(sum(narrow&~broad)),positive=int(sum(diffs>0)),negative=int(sum(diffs<0)),delta=float(diffs.mean()),cue_count=len(diffs),cue_bootstrap=interval.tolist())
# Score the propositions after normalization. No inference inputs or model updates here.
old=dict(np.load(art(1022)/'forms.npz'))
mid=dict(np.load(art(1025)/'forms.npz'))
mid.update(np.load(art(1025)/'extra.npz'))
now=dict(np.load(art(1027)/'raw.npz'))
assert list(now)[:17]==list(mid) and list(mid)[:12]==list(old)
negative={'never','didnot','hadnot','hadnever','didnotever','had never actually served','did not really serve','never actually served','had certainly never served','failed to serve','did not manage to serve','did not actually serve'}
trials={}
reference=ref['clues']
def metric(tokens,role,pht,pol,label):
    fix=int(label in negative)
    xs=[decode(row)for row in tokens]
    tp=np.array([r['facts'][-2]for r in reference])
    expected=[]
    for r in reference:
        left,end=r['y'].split(' . the topic')
        if fix and not r['facts'][-1]:left=left.removesuffix(' served')+' did not serve'
        if not fix and r['facts'][-1]:left=left.removesuffix(' did not serve')+' served'
        expected.append(left+' . the topic'+end)
    match=np.array([e and a==b for (a,e),b in zip(xs,expected)])
    correct=(pol==fix)&(tp==pht)&(role==np.array([r['marks']for r in reference])).all(1)
    return dict(polarity=int(sum(pol==fix)),exact=int(match.sum()),topic=int(sum(tp==pht)),decoded_not=int(sum(('not'in a.split())==bool(fix)for a,e in xs)),eos=int(sum(e for a,e in xs)),frame=int(correct.sum()),head_ok_output_bad=int(sum(correct&~match)))
for i,(k,r) in enumerate(now.items()):
    guard()
    q0=metric(r[:,:20],r[:,40:45],r[:,-3],r[:,-2],k)
    local=metric(r[:,20:40],r[:,40:45],r[:,-3],r[:,-1],k)
    cases=dict(normal=q0,localized=local,negative=k in negative)
    if k in old:
        w0=old[k]
        cases['original']=metric(w0[:,:20],w0[:,20:25],w0[:,25],w0[:,26],k)
    if k in mid:
        assert np.array_equal(np.column_stack([r[:,:20],r[:,40:47]]),mid[k])
    trials[k]=cases
    print(k,[(v['polarity'],v['exact']) for v in (q0,local)])
results['verb_forms']=trials
for n in (1022,1025):
    c=np.load(art(n)/'intervene.npz')
    results['verb_cues_'+str(n)]={k:np.bincount(x[:,-2],minlength=4).tolist()for k,x in zip(c['cues'],c['raw'])}
results['fit_only']={k:v.tolist()for k,v in np.load(art(1026)/'local.npz').items()if k!='centers'}
a0=read(Path('runs/ed_v1020_dec17/result.json'))
assert a0['seeds']==q['seeds']
for name in ['narrow','broad']:
    data=read(art(1023)/(name+'.json'));orig=read(art(1017)/(name+'_text.json'))
    assert len(data)==len(orig)==8192
    for x,y in zip(data,orig):
        assert x.split(' that ')[0]==y.split(' that ')[0]
        assert (' never 'in x or ' not 'in x)==(' not 'in y)
    assert not set(data)&set(r['x'] for a in ref.values()for r in a)
save('summary.json',results)
save('audit.json',audit)
print(json.dumps(brief['broad']))
print(sha(E/'summary.json'),sha(E/'audit.json'))
