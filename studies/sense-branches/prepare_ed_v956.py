import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v956_dec17'
worker=P/'scripts/check_ed_v956.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/semantic_sets_v908.py',P/'scripts/model_ed_v901.py',P/'scripts/evidence_ed_v943.py',P/'scripts/contextual_ed_v932.py',P/'scripts/usage_ed_v944.py',P/'scripts/substitute_ed_v949b.py']}
for path,d in [["research/artifacts/ed_v954_dec17/sentences.json","740173c7b8b9dad0e50a5df34bdd2f491e4aa63181e088ced7e2d529caef662d"],["research/artifacts/ed_v955_dec17/boundary.npz","82f46ac0aa2ed013bce9f05e77055b93bf61c55baf8eb0d8cc988111a75c5ba8"],["research/artifacts/ed_v908_dec17/membership.pt","ca657a12893f6fce5edc6191e662507a1d4b0dce246a3f81b244162905ad9d03"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v933_dec17/graph.npz","7455a621f87d4c2b64fab5d357da4c5fc9712bd90dc0f013e986e4c3ce0dce43"],["research/artifacts/ed_v944_dec17/usage.npz","d63b9eb047e62cf34dc65196abff7d842eb8228b18fcda74e88b67a136a6a484"],["research/artifacts/ed_v949_dec17/stat.npz","56d68f4351d2c002ab70e49ada0c0ad45aa85ee5f69b8da5d759e38d88806491"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=6,solve_cap=0,updates=0,deadline_seconds=120,task="Novel nouns, no template or target information. Compare full input, trained boundary propensity, seeded random segmentation, retaining every word. Frozen CPU calls including repeats 6.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])