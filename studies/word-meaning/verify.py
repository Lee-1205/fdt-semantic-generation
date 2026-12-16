"""Offline arithmetic and source integrity only. No original text, model weights or GPU needed."""
from pathlib import Path
import json,hashlib
p=Path(__file__).resolve().parent
d=json.loads((p/'results.json').read_bytes())
for name,hv in d['code'].items():
    data=(p/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==hv
    compile(data,name,'exec')
for k,r in d['runs'].items():
    u=2040 if k in ('819','821') else 0
    assert r['updates']==r['calls']['train']==u
    if u:
        assert r['calls']['infer']==224 and sum(v['updates']for v in r['arms'].values())==u
        assert len([x for x in r['exports'] if x.endswith('.pt')])==8
for k,t in d['conditions'].items():
    assert t['z']['w']+t['z']['tie']+t['z']['l']==652
    assert t['membership']['w']+t['membership']['tie']+t['membership']['l']==652
    s=t['pred']
    assert s['accuracy']['dev']==sum(t['parts'])==s['isolated']['dev']+t['corrections']-t['regressions']
    assert sum(s['margin'])==47
    if k.endswith('510'):
        assert t['strongest']==[d['permutation'][k][pos]['binary']for pos in ('n','v')]
for k,r in d['reversal'].items():
    for name,value in r['all'].items():
        assert r['short'][name]+r['long'][name]==value==sum(obj[name]for word,obj in r.items()if word not in ('short','long','all'))
    print(k,r['all']['both'],'/128, both orders',r['all']['order_robust'],'/64')
assert d['reversal']['balanced']['all']['order_robust']==14
assert d['reversal']['lexical']['all']['changes']==0
print('Verified summaries and',len(d['code']),'source snapshots. No model inference.')
