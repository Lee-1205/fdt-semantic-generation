from pathlib import Path
import sys,time,shutil,hashlib,json
from memory_ed_v1637 import Watch
from owner_ed_v1637 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1796_dec17'
worker=P/'scripts/check_ed_v1796.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>82*2**30+512*2**20+8*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/read_ed_v1102.py","scripts/event_ed_v1115.py","scripts/connective_ed_v1369.py","scripts/clause_ed_v1421.py","scripts/fields_ed_v1479.py","scripts/realize_ed_v1472.py","scripts/ditransitive_ed_v1484.py","scripts/link_ed_v1463.py","scripts/check_ed_v1497.py","scripts/check_ed_v1498.py","scripts/check_ed_v1499.py","scripts/parenthesis_ed_v1494.py","scripts/graph_read_ed_v1495.py","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1222_dec17/map.npz","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1553_dec17/names.npz","research/artifacts/ed_v1553_dec17/keys.json","scripts/standalone_read_ed_v1562.py","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v1551_dec17/profiles.npz","scripts/case_read_ed_v1563.py","scripts/regular_ed_v1580.py","scripts/english_ed_v1604.py","scripts/analogy_ed_v1635.py","scripts/memory_ed_v1637.py","scripts/owner_ed_v1637.py","scripts/double_ed_v1728.py","research/artifacts/ed_v1735_dec17/packet.npz","scripts/margin_ed_v1744.py","research/artifacts/ed_v1789_dec17/packet.npz","research/artifacts/ed_v1795_dec17/channels.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2250,solve_cap=0,output_mib=8,updates=0,cpu_small=True,protected_free_gib=80,extra_mib=2560,deadline_seconds=120,task="V1796. Test numerical event edits and direct output independently of sense classification")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
