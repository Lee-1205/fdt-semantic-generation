import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
s=json.loads((root/'results.json').read_bytes())
t=s['train']
assert t['seeds'][0]==t['seeds'][1] and t['updates']==1536 and t['rows']==196608 and sum(t['calls'].values())==1584
assert s['pairs']['full']['adverbs']['events']==432
assert s['pairs']['lex']['adverbs']['events']==413
assert s['effective_operator_edits']==444
for name in ('upper','inner','operator','reversed'):
    assert s['pairs']['full']['edit_'+name]['events']==512
def total(phase,keys,field):return sum(s['stream'][phase][k][field] for k in keys)
for field in ('exact','eos','utf','scope','n'):
    assert total('1081',s['stream']['1081'],field)==4176
assert total('1071',s['stream']['1071'],'exact')==3954
assert total('1069',['without_adv_pair','without_adv_long'],'exact')==737
assert total('1069',['adv_pair','adv_long'],'exact')==896
assert total('1079',['novel_mix','nested_chain'],'exact')==493
assert total('1079',['novel_mix','nested_chain'],'before')==384
c=s['collocation']['views']
assert c['frozen']['groups']==[6,8,8,8,1]and c['both']['groups']==[8,8,8,8,1]
assert c['both']['changes']==[3,0]and c['frozen']['diagnosis']==11
print('Verified',len(pins),'files and controlled results')
