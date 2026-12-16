"""Offline check of integrity, consistency and reported comparisons."""
import json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent
d=json.loads((p/'results.json').read_bytes())
for name,digest in d['code'].items():
    b=(p/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest
    compile(b,name,'exec')
for name,x in d['arms'].items():
    for k,ct in [('train',640),('surface',80),('cue',80),('both',80),('joint',160),('long',160)]:
        m=x[k]
        assert m['targets']==ct and m['right']<=ct
        assert m['exact']<=m['n'] and m['both_exact']<=m['both']<=m['pairs']
        for key in ('right','n','targets','exact','pairs','both','wrong_edit','outside_errors'):
            assert sum(y[key]for group,y in x.items()if group.startswith(k+'_'))==m[key]
assert [d['web'][k]['pairs'][0] for k in ['lexical','matched','margin','scrambled','balanced']]==[0,3,5,3,4]
for arm,F,N,C in [('margin',24,24,24),('balanced',1,25,45)]:
    h=d['hold'][arm];g=d['challenge'][arm]
    for k in ('correct','flips'):
        assert h[k]==sum(g[name+'_hold']['right'if k=='correct'else'flip']for name in ('familiar','observed','fresh'))
    assert [h['flips'],h['correct'],h['counts']['carry']]==[F,N,C]
    assert g['verbs']['right']==sum(g[k]['right']for k in ('familiar','observed','fresh'))
    assert g['verbs']['total']==192 and g['keep']['total']==20
assert [d['arms'][k]['both']['wrong_edit']for k in ['margin','logit','semantic','frozen','output']]==[64,61,25,2,0]
assert [d['directions'][k]['joint']['outside']['correct']for k in ('margin','balanced')]==[17,15]
assert [sum(d['runs'][str(k)]['calls'].values())for k in [829,830,832,834,836,837]]==[192,5276,237,42,2,1337]
print("Verified",len(d['code']),"source files and aggregate checks. No training or inference.")
