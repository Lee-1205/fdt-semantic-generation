from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1580_dec17'
worker=P/'scripts/check_ed_v1580.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+10*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/read_ed_v1102.py","scripts/event_ed_v1115.py","scripts/connective_ed_v1369.py","scripts/clause_ed_v1421.py","scripts/fields_ed_v1479.py","scripts/realize_ed_v1472.py","scripts/ditransitive_ed_v1484.py","scripts/link_ed_v1463.py","scripts/check_ed_v1497.py","scripts/check_ed_v1498.py","scripts/check_ed_v1499.py","scripts/parenthesis_ed_v1494.py","scripts/graph_read_ed_v1495.py","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1222_dec17/map.npz","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1553_dec17/names.npz","research/artifacts/ed_v1553_dec17/keys.json","scripts/standalone_read_ed_v1562.py","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v1551_dec17/profiles.npz","scripts/case_read_ed_v1563.py","research/artifacts/ed_v1574_dec17/packet.npz","scripts/regular_ed_v1580.py","research/artifacts/ed_v1577_dec17/packet.npz","research/artifacts/ed_v1561_dec17/packet.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=340,solve_cap=0,output_mib=10,updates=0,deadline_seconds=120,task="V1580. Check grammar corroboration of ambiguous past-tense output, without changing semantic predictions.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
