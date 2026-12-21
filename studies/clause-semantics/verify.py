from pathlib import Path
import json,hashlib
here=Path(__file__).resolve().parent
pins=json.loads((here/'hashes.json').read_bytes())
assert __debug__ and all(hashlib.sha256((here/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=json.loads((here/'scores.json').read_bytes())
f,m,t,a=[s[k]for k in ('FIDELITY','MEMORY','SEMANTICS','SIMILARITY')]
assert sum(d['cpu']['completed']for d in s.values())==24
assert sum(d['cpu']['calls']for d in s.values())==1494
assert all(d['cpu']['all_gone'] and d['cpu']['neural_updates']==0 for d in s.values())
assert f['long']['matched']==f['long']['swap']==f['long']['negation']==320
assert f['contrast']['revised']==f['contrast']['negate']==96
assert [f['source']['all'][k]['verbalized']for k in ('before','initial','revised')]==[4,6,9]
assert f['source']['all']['revised']['whole_excl_punct']==2
assert m['source']['full']['tp']==17 and m['source']['no_prior']['tp']==2
assert m['syntax']['full']['lexical']['las']-m['syntax']['no_context']['lexical']['las']==520
assert t['whole']==t['unique']==t['verb_erased']==687
assert t['gate']['source']['new']['true']==17 and t['gate']['source']['new']['false']==12
assert t['verb']['residual']['items']['win']==10 and t['noun']['residual']['items']['win']==19
assert a['simlex']['n']==983 and a['wordnet']['verb']['heads']==224
assert abs(a['simlex']['scores']['lexical']['all']['rho']-.25808)<.0001
print('Verified file hashes and aggregate checks',len(pins))
