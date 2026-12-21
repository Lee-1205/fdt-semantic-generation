"""Verify the public package without training or network access."""
from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent
def data(k):return json.loads((p/k).read_bytes())
assert __debug__
files=data('hashes.json')
for k,h in files.items():
    b=(p/k).read_bytes()
    assert hashlib.sha256(b).hexdigest()==h,k
    if k.endswith('.py'):compile(b,k,'exec')
s=data('scores.json')
assert s['cpu']['all_gone'] and s['cpu']['completed']==32 and s['cpu']['stops']==[1650]
a=s['natural']['full']['all']
assert a['hits'][5]-a['hits'][1]==a['rescue'][1]-a['damage'][1]==20
assert s['distinct']['score']['alternative_peak']['64']['both']==0
for k,correct,hit,pair in [('old',72,88,16),('linked',168,132,52)]:
    t=s['future'][k]
    assert t['eligible']==192 and t['correct']==correct==t['far']+t['near']
    x=t['output']['score']
    assert x['original']['64']['readout']==192
    a=x['alternative_speaker']['64'];m=t['score']['alternative_speaker']
    assert a['hits']==hit==m['far']+m['near']==m['right_link']+m['wrong_link']
    assert a['both']==pair and a['readout']==a['polarity']==192
for k,d in s['calibration']['scores'].items():
    for sp,z in d.items():
        for field in ('n','old','linked','rescue','damage'):
            assert z['all'][field]==z['single'][field]+z['nested'][field]
        for h in ('all','single','nested','long','complement'):
            x=z[h]
            assert x['linked']-x['old']==x['rescue']-x['damage']
print('verified',len(files),'files and selected aggregate identities')
