import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
s=json.loads((root/'results.json').read_bytes())
assert s['1020']['seeds']==s['1024']['seeds']
for k in ('1020','1024'):
    assert s[k]['updates']==1536 and s[k]['rows']==196608 and sum(s[k]['calls'].values())==1704
assert s['events']['broad']['clues']['exact']==480 and s['events']['narrow']['clues']['exact']==296
assert s['events']['clues_contrast']['gained']==184 and s['events']['clues_contrast']['lost']==0
f=s['balanced']['verb_forms']
assert len(f)==24 and sum(x['normal']['exact']for x in f.values())==7307
assert sum(x['localized']['exact']for x in f.values())==10454
assert sum(x['signed']for x in s['transfer'].values())==2048
assert sum(x['n']for x in s['transfer'].values())==2560
assert sum(x['exact']for x in s['transfer'].values())==1857
assert all(s['tokenizer'][x][1]==10505 for x in s['tokenizer']if x.startswith('They serve'))
print('Verified',len(pins),'files and controlled results')
