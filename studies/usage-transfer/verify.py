"""Verify aggregate checks and snapshot integrity with Python 3.10+."""
import hashlib,json
from pathlib import Path
assert __debug__
p=Path(__file__).resolve().parent
d=json.loads((p/'results.json').read_bytes())
for name,digest in d['code'].items():
    b=(p/name).read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest
    compile(b,name,'exec')
for name,score in d['arms'].items():
    fresh=score['fresh']
    parts=[v for k,v in score.items() if k.startswith('fresh_') and k!='fresh_neutral']
    for k in ['n','needed','word','exact','link','cand','outside','edit']:
        assert fresh[k]==sum(s[k]for s in parts)
    assert fresh['word']==sum(sum(x)for x in d['pernoun'][name].values())
    assert fresh['needed']==192 and fresh['n']==160
assert [d['arms'][k]['fresh']['word'] for k in ('usage','mixed','inverse')]==[144,74,34]
assert [d['patch'][k]['word'] for k in ('replay','null','mixed','inverse')]==[139,64,96,48]
assert d['patch']['replay']['word']==d['arms']['usage']['fresh']['word']-d['arms']['usage']['fresh_long']['word']
assert [sum(d['runs'][k]['calls'].values())for k in ('851','852')]==[42,6502]
assert d['runs']['852']['updates']==3*288
s=d['web_nouns']
assert s['dev']==48 and s['train']==605 and len(s['shuffled']['shuffled_routing'])==24
for k,pair in s['paired'].items():
    a,b=k.split('-vs-')
    assert pair['gains']-pair['losses']==s['correct'][a]-s['correct'][b]
print('Verified',len(d['code']),'files and aggregate checks. No training or inference.')
