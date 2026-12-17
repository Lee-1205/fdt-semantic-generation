from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1284_dec17'
worker=P/'scripts/check_ed_v1284.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>108*2**30+4*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/attachment_ed_v1277.py","research/artifacts/ed_v1093_dec17/train_docs.json","research/artifacts/ed_v1093_dec17/train_words.json","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1113_dec17/train.npz","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1144_dec17/classes.json","research/artifacts/ed_v1144_dec17/train.npz","research/artifacts/ed_v1165_dec17/codes.npz","scripts/lexical_ed_v1166.py","scripts/pool_ed_v1139.py","scripts/residual_ed_v1165.py","scripts/morph_ed_v1094.py","scripts/components_ed_v1096.py","scripts/modifier_ed_v1284.py","scripts/event_ed_v1115.py","scripts/read_ed_v1102.py","research/artifacts/ed_v1277_dec17/fit_only.npz","research/artifacts/ed_v1277_dec17/binding.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=29,solve_cap=27,output_mib=4,updates=0,deadline_seconds=120,task="V1284. Training only. Separate boundary reliability from attachment using contextual fuzzy coordinates.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
