"""Offline check of integrity, consistency and reported comparisons."""
import json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
d=json.loads((p/'results.json').read_bytes())
for name,digest in d['code'].items():
    b=(p/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest
    compile(b,name,'exec')
a=d['arms']
assert len(a)==9 and len(d['web'])==9
for name,s in a.items():
    for p in ['0','1','2']:
        old=s['old_'+p]
        assert old['n']==240
        for k in ['n','noun','word','link','exact','aligned','stray']:
            assert old[k]==sum(s[t+'_'+p][k]for t in ['near','neg','pre','post','long','two_clauses'])
        assert old['aligned']<=min(old['word'],old['link'],old['noun'])
        if p!='0' and not name.startswith('841'):
            assert s['new_'+p]['n']==144
            assert s[p]['word']==old['word']+s['new_'+p]['word']
    assert d['web'][name]['n']==1118 and d['web'][name]['pairs'][1]==47
assert [a['841_'+k]['old_1']['word']for k in ('direct','linked','randomized')]==[118,179,111]
assert [d['swap'][k]['correct_to_other']for k in ['replay','control','same','Kp','Kc','both']]==[0,0,19,86,58,132]
assert all(a>b for a,b in zip(d['swap']['both']['blocks'],d['swap']['same']['blocks']))
s=a['848_roles']['long_1']
assert [s[k]for k in ['link','cand','edit','word']]==[24,22,10,9]
assert [sum(d['runs'][str(k)]['calls'].values())for k in [840,841,843,844,848]]==[206,4337,136,6014,6014]
print("Verified",len(d['code']),"source files and aggregate checks. No training or inference.")
