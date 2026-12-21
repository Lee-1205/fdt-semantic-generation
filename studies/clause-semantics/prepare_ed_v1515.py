from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1515_dec17'
worker=P/'scripts/check_ed_v1515.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+6*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/read_ed_v1102.py","scripts/event_ed_v1115.py","scripts/connective_ed_v1369.py","research/artifacts/ed_v1094_dec17/grammar.json","scripts/clause_ed_v1421.py","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1222_dec17/map.npz","research/artifacts/ed_v1317_dec17/reader.json","research/artifacts/ed_v1140_dec17/keys.json","research/artifacts/ed_v1506_dec17/fit.npz","scripts/graph_read_ed_v1495.py","scripts/realize_ed_v1472.py","research/artifacts/ed_v1513_dec17/dev.npz","research/artifacts/ed_v1513_dec17/transfer.npz","research/artifacts/ed_v1513_dec17/probe.npz","research/artifacts/ed_v1513_dec17/source.npz","research/artifacts/ed_v1513_dec17/contrast.npz","scripts/tense_read_ed_v1515.py"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=390,solve_cap=0,output_mib=6,updates=0,deadline_seconds=120,task="V1515. Preserve independent beneficiary and quantity slots when degree is absent. Separate interventions.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
