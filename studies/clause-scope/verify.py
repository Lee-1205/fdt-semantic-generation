"""Integrity checks for the aggregate evidence. No model calls."""
from pathlib import Path
import hashlib,json
here=Path(__file__).resolve().parent
def read(k):return json.loads((here/k).read_bytes())
pins=read('hashes.json')
assert __debug__ and all(hashlib.sha256((here/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores.json')
assert s['fit']['full']==153 and s['fit']['correct']==118
for name,old,now,n,predicted in [('dev',2,8,17,18),('transfer',4,8,10,15),('probe',1,3,8,14)]:
    b=s[name]['baseline'];a=s[name]['first']
    assert b['true']==old and a['true']==now and a['positive']==n and a['candidates']==predicted
    assert s['natural_later'][name]['1495']['true']==now
assert [s['joint'][str(i)]['measure']['strict']for i in [1480,1483,1485]]==[0,0,256]
assert [sum(q['text'] if q.get('chosen',0)>0 else 0 for q in s['new_combinations'][v].values()) for v in ['1493','1495']]==[200,352]
assert sum(q['n'] for q in s['long'].values())==160
for q in s['long'].values():
    assert q['verbatim']==q['heads']==q['erase_insert']==q['swap_inside']==q['n']==2*q['one_change_pairs']
print('Verified',len(pins),'files and study counts.')
