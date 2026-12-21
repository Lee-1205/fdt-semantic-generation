from pathlib import Path
import sys,time,shutil,hashlib,json
from memory_ed_v1799 import Watch
from owner_ed_v1799 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1847_dec17'
worker=P/'scripts/check_ed_v1847.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>82*2**30+512*2**20+88*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/components_ed_v1096.py","scripts/read_ed_v1102.py","scripts/event_ed_v1115.py","scripts/connective_ed_v1369.py","scripts/clause_ed_v1421.py","scripts/fields_ed_v1479.py","scripts/realize_ed_v1472.py","scripts/ditransitive_ed_v1484.py","scripts/link_ed_v1463.py","scripts/check_ed_v1497.py","scripts/check_ed_v1498.py","scripts/check_ed_v1499.py","scripts/parenthesis_ed_v1494.py","scripts/graph_read_ed_v1495.py","research/artifacts/ed_v1096_dec17/roots.json","scripts/alternate_ed_v1574.py","scripts/blend_ed_v1570.py","research/artifacts/ed_v1571_dec17/bank.npz","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1528_dec17/vectors.npz","research/artifacts/ed_v1144_dec17/classes.json","scripts/calibrate_ed_v1576.py","scripts/signed_ed_v1107.py","scripts/morph_ed_v1094.py","research/artifacts/ed_v1113_dec17/bank.npz","scripts/separate_ed_v1585.py","research/artifacts/ed_v1589_dec17/prototype.npz","scripts/aligned_ed_v1599.py","scripts/frame_ed_v1602.py","research/artifacts/ed_v1477_dec17/temporal.json","scripts/joint_ed_v1612.py","research/artifacts/ed_v1619_dec17/votes.npz","scripts/fuzzy_ed_v1620.py","scripts/triplet_ed_v1626.py","scripts/paradigm_ed_v1634.py","scripts/modifier_ed_v1690.py","scripts/auxiliary_ed_v1699.py","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1222_dec17/map.npz","research/artifacts/ed_v1553_dec17/names.npz","research/artifacts/ed_v1553_dec17/keys.json","scripts/standalone_read_ed_v1562.py","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v1551_dec17/profiles.npz","scripts/case_read_ed_v1563.py","scripts/regular_ed_v1580.py","scripts/english_ed_v1604.py","scripts/analogy_ed_v1635.py","scripts/double_ed_v1728.py","scripts/margin_ed_v1744.py","scripts/invariant_ed_v1797.py","scripts/memory_ed_v1799.py","scripts/owner_ed_v1799.py","scripts/finite_ed_v1810.py","scripts/evidence_ed_v1817.py","research/artifacts/ed_v1814_dec17/states.npz","research/artifacts/ed_v1814_dec17/panel.npz","research/artifacts/ed_v1814_dec17/options.npz","research/artifacts/ed_v1814_dec17/function.npz","research/artifacts/ed_v1832_dec17/words1813.npz","research/artifacts/ed_v1824_dec17/states.npz","research/artifacts/ed_v1824_dec17/panel.npz","research/artifacts/ed_v1824_dec17/options.npz","research/artifacts/ed_v1824_dec17/function.npz","research/artifacts/ed_v1832_dec17/words1827.npz","research/artifacts/ed_v1843_dec17/states.npz","research/artifacts/ed_v1843_dec17/panel.npz","research/artifacts/ed_v1843_dec17/options.npz","research/artifacts/ed_v1843_dec17/function.npz","research/artifacts/ed_v1843_dec17/words1842.npz","research/artifacts/ed_v1837_dec17/scores1813.npz","research/artifacts/ed_v1846_dec17/morph1813.npz","research/artifacts/ed_v1837_dec17/scores1827.npz","research/artifacts/ed_v1846_dec17/morph1827.npz","research/artifacts/ed_v1843_dec17/scores1842.npz","research/artifacts/ed_v1846_dec17/morph1842.npz","scripts/argument_ed_v1838.py","scripts/constraints_ed_v1846.py"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=200,solve_cap=0,output_mib=88,updates=0,cpu_small=True,protected_free_gib=80,extra_mib=2560,deadline_seconds=120,task="V1847. Bind independent open subject and patient roles under finite morphology")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
