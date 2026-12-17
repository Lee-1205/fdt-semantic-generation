from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1182_dec17'
worker=P/'scripts/check_ed_v1182.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(p):sha(p)for p in [worker]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/read_ed_v1147.py","scripts/project_ed_v1136.py","scripts/realize_ed_v1137.py","scripts/order_ed_v1155.py","scripts/packet_ed_v1150.py","scripts/lex_ed_v1164.py","scripts/components_ed_v1096.py","scripts/spelling_ed_v1120.py","scripts/noun_ed_v1176.py","scripts/model_ed_v1146.py","scripts/combine_ed_v1097.py","scripts/morph_ed_v1094.py","scripts/event_ed_v1115.py","scripts/pool_ed_v1139.py","scripts/read_ed_v1102.py","scripts/lexical_ed_v1166.py","scripts/residual_ed_v1165.py","scripts/web_ed_v1160.py","scripts/argument_ed_v1175.py","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v1114_dec17/vocab.json","research/artifacts/ed_v1119_dec17/spell.json","research/artifacts/ed_v1140_dec17/decoder.npz","research/artifacts/ed_v1150_dec17/layout.npz","research/artifacts/ed_v1155_dec17/learned.npz","research/artifacts/ed_v1163_dec17/projection.npz","research/artifacts/ed_v1165_dec17/maps.npz","research/artifacts/ed_v1165_dec17/comparison.json","research/artifacts/ed_v1166_dec17/reader.npz","research/artifacts/ed_v1174_dec17/inflections.json","research/artifacts/ed_v1174_dec17/cues.npz","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1113_dec17/bank.npz","research/artifacts/ed_v1140_dec17/pool.npz","research/artifacts/ed_v1140_dec17/keys.json","research/artifacts/ed_v1144_dec17/classes.json","research/artifacts/ed_v1150_dec17/aliases.json","research/artifacts/ed_v1155_dec17/learned.npz","research/artifacts/ed_v1165_dec17/codes.npz","research/artifacts/ed_v1166_dec17/adjunct.npz","research/artifacts/ed_v1174_dec17/cues.npz","research/artifacts/ed_v1178_dec17/source.json","runs/ed_v1146_dec17/tree_1932.pt"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=22,solve_cap=0,updates=0,deadline_seconds=120,task="V1182. Two-input spelling erratum. Same frozen parameters and numerical packet readers.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
