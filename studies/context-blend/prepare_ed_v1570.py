from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1570_dec17'
worker=P/'scripts/check_ed_v1570.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+7*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/read_ed_v1102.py","scripts/event_ed_v1115.py","scripts/connective_ed_v1369.py","scripts/clause_ed_v1421.py","scripts/fields_ed_v1479.py","scripts/realize_ed_v1472.py","scripts/ditransitive_ed_v1484.py","scripts/link_ed_v1463.py","scripts/check_ed_v1497.py","scripts/check_ed_v1498.py","scripts/check_ed_v1499.py","scripts/parenthesis_ed_v1494.py","scripts/graph_read_ed_v1495.py","research/artifacts/ed_v1096_dec17/roots.json","scripts/signed_ed_v1107.py","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v900_dec17/split.npz","research/artifacts/ed_v1100_dec17/fit.npz","research/artifacts/ed_v1100_dec17/fit_audit.npz","research/artifacts/ed_v1100_dec17/dev.npz","research/artifacts/ed_v1100_dec17/dev_audit.npz","research/artifacts/ed_v1107_dec17/dev.npz","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1565_dec17/summary.json","scripts/blend_ed_v1570.py","research/artifacts/ed_v1566_dec17/pred.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=260,solve_cap=44,output_mib=7,updates=0,deadline_seconds=120,task="V1570. Calibrate additive prior on disjoint root predictions with inner exclusions.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
