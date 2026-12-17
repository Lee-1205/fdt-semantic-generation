"""V1173. Post-run independent score and audit. No inference. Run only once in the local research root."""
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
E=Path('../outputs/FDT_RESIDUAL_CHANNELS_20261217_evidence')
import numpy as np

def ar(i,n):return dict(np.load(art(i)/(n+'.npz'),allow_pickle=False))
def ob(i,n):return read(art(i)/(n+'.json'))

import re
from collections import Counter

from collections import defaultdict
def write(name,val):
    with (E/(name+'.json')).open('x',encoding='utf8')as f:json.dump(val,f,allow_nan=False,indent=1)
checks={};seen={}
for i in range(1170,1173):
    f=ob(i,'cpu_preflight_owned/final_status');guard()
    assert f['actual']['identity_verified']and f['exit']['all_owned_processes_gone']and f['exit']['proxy_exit_code']==int(i==1158)
    p=ob(i,'proposal')
    if i!=1158:assert f['report']['plan_SHA']==sha(art(i)/'proposal.json')and f['report']['calls']<=p['max_calls']and f['report']['solves']==p['solve_cap']and not f['report']['updates']
    for k,v in p['files'].items():
        if k not in seen:seen[k]=sha(k)
        assert seen[k]==v
    checks[i]=dict(plan=sha(art(i)/'proposal.json'),sha={x.name:sha(x)for x in art(i).iterdir()if x.is_file()},exit=f['exit']['proxy_exit_code'],gone=f['exit']['all_owned_processes_gone'],report=f.get('report'))

for i,j in read(E/'checks.json').items():
    guard()
    for k,d in j['sha'].items():assert sha(art(int(i))/k)==d
def audit(part,gen,enc,dec):
    t=ob(gen,'targets');w=ob(gen,'source');a=ar(enc,part+'_audit');o=a['o'].tolist()
    assert len(w)==len(t)==len(o)-1 and np.array_equal(np.diff(o),list(map(len,w)))
    assert len(set(tuple(s) for s in w))== (1088 if gen==1157 else 306)
    table={};local=[];coll=defaultdict(Counter);collapsed={};words=defaultdict(Counter)
    for arm in ('plain','plain_adjunct','split','split_adjunct'):
        p=ar(enc,part+'_'+arm);off=p['offset'].tolist()
        pred=a[arm+'_h'].tolist();site=a[arm+'_site'].tolist();ix={v:j for j,(s,u,v,b)in enumerate(pred)}
        assert len(ix)==len(pred)
        bysent=Counter(y[0]for y in pred)
        packet=ar(enc,part+'_'+arm+'_payload')
        for key in ('legacy','relearned','residual','rotated'):
            guard();q=ob(dec,part+'_'+arm+'_'+key);out=q['out'];order=q['order'];values=q['values']
            for j,(s,u,v,b)in enumerate(pred):
                l,r=off[j:j+2];assert sorted(order[j])==list(range(r-l)) and site[l:l+3]==[u,v,b] and all(o[s]<=i<o[s+1]for i in site[l:r])
                y=[values[l+i] for i in order[j]]
                assert out[j]==(' '.join(y) if all(y)else None)
            m=defaultdict(Counter);rows={};details=arm=='split_adjunct'and key=='residual'
            for s,row in enumerate(t):
                group=row['group'];variant=row['variant'];base=row['base'];kind=variant.rstrip('0123456789')
                labels=('total','group_'+group,'kind_'+kind,'variant_'+variant)
                sentence=bysent[s]==len(row['events'])
                ordered=[]
                for ev in row['events']:
                    attrs=ev['attributes'];gold=' '.join(ev['expect'])
                    assert ev['head']==[attrs[k]for k in 'SVO'] and ev['expect']==[w[s][x].lower()for x in sorted(attrs.values())]
                    u,v,b=[o[s]+x for x in ev['head']];j=ix.get(v)
                    role=j is not None and pred[j]==[s,u,v,b];sites=[o[s]+x for x in sorted(attrs.values())]
                    seq=[];y=None;core=False
                    if j is not None:
                        l,r=off[j:j+2];y=out[j];ordered.append(j)
                        seq=[site[l+h]for h in order[j]]
                        core=role and values[l:l+3]==[w[s][x].lower()for x in ev['head']]
                        if details and group=='missing':
                            sig=tuple(packet[k][l:r].tobytes() for k in ('P','old','backup'))+tuple(p[k][l:r].tobytes()for k in ('kind','neg'))+(p['modes'][j].tobytes(),)
                            coll[sig][gold]+=1
                            assert collapsed.setdefault(sig,y)==y
                            for pos in range(l,r):
                                vec=tuple(packet[k][pos].tobytes()for k in ('P','old','backup'))
                                words[vec][w[s][site[pos]-o[s]].lower()]+=1
                    good=role and seq==sites and y==gold
                    reason='miss' if j is None else 'role' if not role else 'attachment' if sorted(seq)!=sites else 'order' if sites!=seq else 'blank' if y is None else 'word' if y!=gold else 'ok'
                    sentence=sentence and good
                    for label in labels:
                        z=m[label];z['n']+=1;z['role']+=role;z['core']+=core;z['correct']+=good;z['emitted']+=bool(y)
                        z['locations']+=role and sorted(seq)==sites;z['ordered']+=role and seq==sites
                        z['failure_'+reason]+=not good
                        if 'N'in attrs:
                            z['negative']+=1;z['negative_bound']+=role and o[s]+attrs['N']in seq and 'not'in (y or '').split()
                        elif 'not'in (y or '').split():z['extra_not']+=1
                    if details:local.append(dict(sentence=s,group=group,variant=variant,gold=gold,out=y,category=reason,source=w[s]if len(w[s])<32 else None))
                sentence=sentence and ordered==sorted(ordered)
                for label in labels:
                    m[label]['rows']+=1;m[label]['all_events']+=sentence
                assert (group,base,variant)not in rows
                rows[group,base,variant]=sentence
            pairs=defaultdict(Counter)
            for (g,b,v),correct in rows.items():
                if v.startswith('long'):continue
                links=[]
                if v.startswith('modal'):
                    if v[-1]=='0':links.append(('negation',v[:-1]+'1'))
                    if v[-2]=='0':links.append(('inversion','modal1'+v[-1]))
                elif v.endswith('0'):links.append((v[:-1],v[:-1]+'1'))
                for family,other in links:
                    pairs[family]['n']+=1;pairs[family]['both']+=correct and rows[g,b,other]
            c=m['total'];c['predicted']=len(pred);c['extra']=len(pred)-c['n']+c['failure_miss']
            c['emitted_all']=sum(bool(x)for x in out)
            assert c['correct']+sum(v for k,v in c.items()if k.startswith('failure_'))==c['n']
            table[arm+'_'+key]=dict(scores=dict(m),pairs=dict(pairs))
    def bound(hist):
        return dict(rows=sum(sum(c.values())for c in hist.values()),classes=len(hist),ambiguous=sum(len(c)>1 for c in hist.values()),ceiling=sum(max(c.values())for c in hist.values()))
    if coll:
        table['missing_collisions']=dict(events=bound(coll),slots=bound(words))
    return table,local
final={};logs={}
for t in [('controlled',1157,1167,1168),('fresh',1170,1171,1172)]:
    final[t[0]],logs[t[0]]=audit(*t)
    print(t[0],final[t[0]]['split_adjunct_residual']['scores']['total'],final[t[0]].get('missing_collisions'))
guard()
for k,d in final.items():write(k,d)
write('local_control_rows',logs)
write('audit_final',dict(checks=checks,postprocess_calls=0,pins={k.name:sha(k)for k in E.glob('*.json')},source=sha(__file__)))
