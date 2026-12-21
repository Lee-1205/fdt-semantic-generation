from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1510_dec17'
worker=P/'scripts/check_ed_v1510.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>105*2**30+48*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/read_ed_v1102.py","scripts/event_ed_v1115.py","scripts/connective_ed_v1369.py","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1094_dec17/grammar.json","scripts/clause_ed_v1421.py","scripts/model_ed_v1146.py","runs/ed_v1146_dec17/tree_1932.pt","scripts/web_ed_v1113.py","scripts/combine_ed_v1097.py","scripts/morph_ed_v1094.py","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1509_dec17/source.json","research/artifacts/ed_v1509_dec17/contrast.json","scripts/link_ed_v1463.py","scripts/verifier_ed_v1501.py","research/artifacts/ed_v1144_dec17/classes.json","research/artifacts/ed_v1463_dec17/fit.npz","research/artifacts/ed_v1501_dec17/fit.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=42,solve_cap=0,output_mib=48,updates=0,deadline_seconds=120,task="V1510. Run frozen P and C binding network and two registered link variants on fresh sources.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
