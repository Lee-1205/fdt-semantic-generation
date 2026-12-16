"""Arithmetic audit using only the public aggregate files."""
import json
from pathlib import Path
def read(name):return json.loads(Path(__file__).with_name(name).read_bytes())
s=read('scope.json');m=read('matrix.json')
assert __debug__
for version,u in s['runs'].items():
    assert u['updates']==(0 if version=='728' else 224)
    assert u['exposure']==(0 if version=='728' else 845*16)
    assert u['aux']==(13604*16 if version=='727' else 0)
    assert len(u['train'])==(0 if version=='728' else 16)
    assert len(u['full_states'])==(0 if version=='728' else 5)
    assert u['calls']=={'726':627,'727':646,'728':326}[version]
assert s['runs']['727']['gate']==s['runs']['728']['gate']
for version,web in s['web'].items():
    assert web==dict(n=496,scored=43,graph_changed=0,text_changed=0)
for panel,n in [('old',30),('triplet',60),('embedded',36),('long',48)]:
    agg=s['panels'][panel+'_all']
    for method,counts in agg.items():
        g=s['gains'][panel][method]
        assert counts['head']==agg['same']['head']+g['gained']-g['lost']
        assert counts['n']==n and 0<=counts['joint']<=counts['local_matrix']<=counts['local']<=counts['head']<=n
        assert counts['joint']<=counts['canonical']and counts['seq']<=counts['canonical']
        if panel!='old':
            for key,v in counts.items():
                assert sum(s['panels'][panel+'_'+name][method][key] for name in ('count','action','initial'))==v
    assert s['diagnosis'][panel]['accepted']==agg['both']['joint']
for method in ('same','learned','both'):
    assert m[method]['local_matrix']==s['panels']['long_all'][{'learned':'one'}.get(method,method)]['local_matrix']
    assert m[method]['plus_time']<=m[method]['plus_agent']<=m[method]['local_matrix']
assert sum(m['first'].values())==48
assert m['first']['joint']==m['both']['strict']==6
assert [m['triplet'][z]['same_text']for z in ('same','both')]==[17,4]
print('PASS, aggregate arithmetic only')
