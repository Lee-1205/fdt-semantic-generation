from pathlib import Path
import json,hashlib
base=Path(__file__).resolve().parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
pins=read('hashes')
assert __debug__ and all(hashlib.sha256((base/k).read_bytes()).hexdigest()==v for k,v in pins.items())
s=read('scores')
assert s['training']['distinct']==98094 and s['dev']['documents']==66
assert s['semantic']['fixed']['n']==6568 and s['semantic']['fixed']['words']==504
assert s['english']['top']['supported']['hits']['doc']==4316
assert s['english']['pairs']['all']['hits']['doc']==55 and s['retained']['doc']['both']==1730
assert s['anchors']['prior']['all']['anchors']==1018
assert s['within']['prior']['fine']['n']==15328
for section in ['prior','residual']:
    t=s['anchors'][section]['all']
    assert t['hit']>t['null95'][1]
print('Verified',len(pins),'files and aggregate results')
