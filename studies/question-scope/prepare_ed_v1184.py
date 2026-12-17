from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1184_dec17'
worker=P/'scripts/check_ed_v1184.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(p):sha(p)for p in [worker]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/read_ed_v1147.py","scripts/project_ed_v1136.py","scripts/realize_ed_v1137.py","scripts/order_ed_v1155.py","scripts/packet_ed_v1150.py","scripts/lexical_ed_v1166.py","scripts/pool_ed_v1139.py","scripts/residual_ed_v1165.py","scripts/components_ed_v1096.py","scripts/spelling_ed_v1120.py","scripts/morph_ed_v1094.py","scripts/event_ed_v1115.py","scripts/read_ed_v1102.py","scripts/model_ed_v1146.py","research/artifacts/ed_v1093_dec17/train_tags.json","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1150_dec17/layout.npz","research/artifacts/ed_v1155_dec17/learned.npz","research/artifacts/ed_v1178_dec17/source.json","research/artifacts/ed_v1179_dec17/after_audit.npz","research/artifacts/ed_v1179_dec17/numerical.npz","runs/ed_v1146_dec17/tree_1932.pt"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=12,solve_cap=0,updates=0,deadline_seconds=120,task="V1184. Diagnostic intervention on grammar coordinates only. Freeze fuzzy channels and compare raw evidence without changing thresholds.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
