import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
assert __debug__
pins=json.loads((root/'hashes.json').read_bytes())
for k,v in pins.items():assert hashlib.sha256((root/k).read_bytes()).hexdigest()==v
s=json.loads((root/'results.json').read_bytes())
assert s['scope']['roots']==s['scope']['training']+s['scope']['held']==14097
assert s['soft']['active']==s['hard']['active']==1024
assert s['hard']['total']==84581 and s['soft']['total']==2491647
assert s['families']['soft'][0]['n']==104979
assert s['context']['packet24']['n']==8535 and s['context']['base']['mean']==.5
assert s['web']['pred']['all']==[7963,7809,7181,7150,6962]
assert s['scope']['web_words']==25147 and s['scope']['distinct_ranked']==14097
print('Verified',len(pins),'files and controlled results')
