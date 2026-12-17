"""V988. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_SENSE_EXPOSURE_20261217_evidence')
import numpy as np
keys=list(map(str,range(966,988)))
fail=set()
audit={}
for num in keys:
    q=art(num);guard()
    row=dict(files={p.name:sha(p)for p in q.iterdir()if p.is_file()})
    if num not in ['972','975','976','977']:
        t=q/'cpu_preflight_owned/final_status.json';a=read(t)
        assert a['actual']['identity_verified']and a['exit']['all_owned_processes_gone']and a['launches']==1
        assert a['status']==('STOPPED'if num in fail else 'CPU_PREFLIGHT_PASS')
        plan=read(q/'proposal.json')
        assert plan['authorized']==False
        for path,d in plan['files'].items():
            guard();assert sha(path)==d
        if num not in fail:
            assert a['worker_exit_code']==0 and a['report']['plan_SHA']==row['files']['proposal.json']
            assert a['report']['updates']==0 and a['report']['calls']==plan['max_calls']
        if num in ('967','970','973','983','986'):
            assert not (set(Path(v).name for v in plan['files'])&{'labels.json','translation.json','scoring.json','semcor.zip','contrasts.npz','choice.npz'})
        if num in ('973',):
            assert 'scoring' not in Path('scripts/check_ed_v'+num+'.py').read_text()
        row.update(terminal=a['status'],native=int(a['actual']['ProcessId']),exit=a['worker_exit_code'],seconds=a['seconds'],
              calls=a['report']['calls']if num not in fail else None,final_status_sha=sha(t),all_gone=True)
    audit[num]=row
results={str(k):read(art(k)/'metrics.json')for k in [968,971,974,984,987]}
for k in (984,987):results[str(k)+'T']=read(art(k)/'transfer.json')
for k in (966,979,980,981,982,985):results[str(k)]=read(art(k)/'audit.json')
for k,n in [(975,'english'),(976,'tagged'),(977,'english')]:
    u=read(art(k)/(n+'.json'))
    assert u['sha']==sha(art(k)/(n+'.bz2'))
    results[str(k)]=u
    audit[str(k)]['script']=sha(Path('scripts/sources_ed_v%d.py'%k))
assert sha(art(898)/'LICENSE')==sha(art(980)/'LICENSE')
assert sum(a.get('calls',0) for a in audit.values())==2
# Reconstruct independent integer totals from the underlying fixed word-score arrays.
z=np.load(art('946c')/'choice.npz')
u=np.load(art(945)/'predictions.npz')
index=z['test'];truth=z['gold'];ptr=u['ptr'];h=u['address']
t=read(art(900)/'scoring.json')['test'];o=np.load(art(900)/'split.npz')['offsets']
assert np.array_equal(index,[o[i+32229]+j-o[32229]for i,(_,ys,d,k)in enumerate(t)for j,c in ys])
docs=np.array([d for _,ys,d,_ in t for _ in ys]);assert len(set(docs))==66
_,ix,num=np.unique(docs,return_inverse=True,return_counts=True)
ix=ix.flatten()
pred={};macro={}
for n,file in [(983,984),(986,987)]:
    r=np.load(art(n)/'corpus.npz')
    for m in r.files:
        guard()
        q=r[m]
        old=np.load(art(file)/('corpus_'+m+'.npz'))
        out=np.zeros(len(index))
        for i,j in enumerate(index):
            a,b=ptr[j:j+2]
            if b==a:continue
            win=np.flatnonzero(q[a:b]==q[a:b].max())+a
            out[i]=np.count_nonzero(h[win]==truth[i])/len(win)
        assert np.array_equal(out,old['hit'])and abs(out.mean()-results[str(file)]['corpus'][m]['top'])<1e-10
        if m in pred:assert np.array_equal(pred[m],out)
        pred[m]=out;macro[m]=old['macro']
base=np.load(art(944)/'usage.npz')['size']
add=np.load(art(982)/'all.npz')['count']
assert np.array_equal(add,np.load(art(985)/'ctrl.npz')['count'])
bins={}
for k,keep in dict(zero_to_some=(base==0)&(add>0),never=(base+add==0),both=(base>0)&(add>0),old=(base>0)&(add==0),all_mapped=(base>=0)).items():
    mask=(truth>=0)&keep[truth]
    bins[k]=dict(n=int(mask.sum()),**{m:float(p[mask].mean())for m,p in pred.items()})
rng=np.random.default_rng(988);pick=rng.integers(len(num),size=(4000,len(num)))
draw=rng.integers(583,size=(4000,583))
paired={}
for a,b in [('s95','local'),('s95','s5'),('manual','local'),('all','local'),('all','ctrl'),('all','manual'),('all','p10'),('all','p40'),('with_prior','joint'),('expanded','local'),('expanded','all')]:
    diff=pred[a]-pred[b]
    val=np.bincount(ix,weights=diff)[pick].sum(1)/num[pick].sum(1)
    md=macro[a]-macro[b]
    bound=lambda d:np.quantile(d,[.025,.975]).tolist()
    paired[a+'-'+b]=dict(mean=float(diff.mean()),interval=bound(val),macro=float(md.mean()),macro_interval=bound(md[draw].mean(1)),
      better=int((diff>0).sum()),worse=int((diff<0).sum()),net_docs=int((np.bincount(ix,weights=diff)>0).sum()))
guard()
# Shuffle effect measured among events from forms with at least two meanings.
g=np.load(art(942)/'definition.npz');a=np.load(art(980)/'train.npz')
s=a['at'];y=a['h'];o=a['o'];word=a['x'][s]
begin=g['ext'][word];n=g['ext'][word+1]-begin
owner=np.repeat(np.arange(len(n)),n)
cols=np.repeat(begin-n.cumsum()+n,n)+np.arange(len(owner))
good=np.bincount(owner,weights=g['more'][cols]==y[owner],minlength=len(s))==1
word=word[good];y=y[good];assert np.array_equal(np.bincount(y,minlength=len(base)),add)
perm=np.argsort(word,kind='stable')
src=np.lexsort((np.random.default_rng(1985).random(len(word)),word))
assert np.array_equal(word[src],word[perm])
shuf=int((y[perm]!=y[src]).sum())
byword=np.unique(word.astype(np.int64)*70184+y)//70184
multi=np.bincount(byword,minlength=151275)>1
words=read(art(900)/'keys.json')['vocab']
reader=np.load(art(979)/'rows.npz')
X=reader['x'];O=reader['o'];q=reader['part']
occ=np.flatnonzero(np.isin(X,[words.index(w)for w in ['serve','serving','serves','served']]))
row=np.searchsorted(O,occ,side='right')-1
def nearby(terms):
    return int(sum(bool({words[w]for w in X[O[i]:O[i+1]]}&set(terms.split())) for i in set(row)))
for size in (5,25,95):
    guard()
    mem=np.load(art(981)/('memory%d.npz'%size))
    assert np.array_equal(mem['count'],np.bincount(X[np.repeat(q<size,np.diff(O))],minlength=151275))
serve=dict(forms=len(occ),sentences=len(set(row)),tennis=nearby('tennis'),prison_related=nearby('prison sentence jail sentences parole imprisonment'))
panels=read(art(984)/'details.json')
sentences=read(art(972)/'sentences.json')
samples=[]
for i in range(0,len(panels),32):
    a=panels[i]
    samples.append(dict(word=a[0]['word'],width=a[0]['width'],base=[int(base[r['gold']])for r in a],added=[int(add[r['gold']])for r in a]))
for k in ['local','all','expanded','with_prior','manual']:
    for same in (0,1):
        both=sum(all(t[k][0]==t['gold']for t in a)for i,a in enumerate(panels)if (i//16)%2==same)
        assert both==results['984T']['all_'+('repeat'if same else 'switch')][k]['both']
examples=[dict(text=sentences[i],outputs=panels[i])for i in [256,264,272,280]]
results['988']=dict(covered=int((base>0).sum()),combined=int((base+add>0).sum()),multi=int(multi[word].sum()),altered=shuf,matched=int(good.sum()),by_support=bins,paired=paired,serve=serve,selected=samples)
guard()
E.mkdir(exist_ok=False)
for name,data in [('audit',audit),('results',results),('cases',examples)]:
    f=E/(name+'.json')
    with f.open('x')as fp:json.dump(data,fp,indent=1)
    print(name,sha(f))
print('PASS',len(audit),time.monotonic()-start)
