from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
def load(s):return json.loads((root/s).read_bytes())
assert __debug__
for f,digest in load('hashes.json').items():
    assert hashlib.sha256((root/f).read_bytes()).hexdigest()==digest,f
s=load('scores.json')
assert s['cpu']['neural_updates']==0 and s['cpu']['completed']==49
assert len(s['cpu']['stops'])==3 and s['cpu']['all_gone']
f=s['fixed']['counts']
assert f['near64']['total']+f['far']['total']==f['one']['correct']==256
assert f['one']['negative']==f['one']['original']==256
assert f['both']['both']==128 and f['opposed']['silent']==16
assert s['stress']['counts']['both']['both']==116
assert s['fixed']['probes']['related_restricted']['text']==88
t=s['summary']
for n,v in t['restricted'].items():
    assert v['choice']==s['strict']['stats'][n]['selected']==v['emitted']
    assert 4*v['groups']==v['both']<=v['emitted']//2
assert t['restricted']['prior']['choice']==216 and t['restricted']['swap']['choice']==104
assert t['source']==[316,320] and t['panel']==320
assert t['common']==192 and t['large']==3323
assert t['all_candidates']['1745_small']['object_only']['emitted']==68
assert t['all_candidates']['1745_large']['prior_joint']['emitted']==4
assert t['all_candidates']['1748_large']['sense_joint']['emitted']==40
for k in ('blended','additional'):
    a,b=t['gates']['1743'][k]
    assert a==b and a['accepted']>0
print('File digests and aggregate controls verified')
