import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v994_dec17'
worker=P/'scripts/check_ed_v994.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/semantic_sets_v908.py',P/'scripts/model_ed_v901.py',P/'scripts/evidence_ed_v943.py',P/'scripts/contextual_ed_v932.py',P/'scripts/usage_ed_v944.py',P/'scripts/grammar_ed_v966.py',P/'scripts/residual_ed_v970.py',P/'scripts/association_ed_v982.py']}
for path,d in [["research/artifacts/ed_v955_dec17/boundary.npz","82f46ac0aa2ed013bce9f05e77055b93bf61c55baf8eb0d8cc988111a75c5ba8"],["research/artifacts/ed_v908_dec17/membership.pt","ca657a12893f6fce5edc6191e662507a1d4b0dce246a3f81b244162905ad9d03"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v933_dec17/graph.npz","7455a621f87d4c2b64fab5d357da4c5fc9712bd90dc0f013e986e4c3ce0dce43"],["research/artifacts/ed_v944_dec17/usage.npz","d63b9eb047e62cf34dc65196abff7d842eb8228b18fcda74e88b67a136a6a484"],["research/artifacts/ed_v966_dec17/model.npz","3aa3437c3eaf0bcc02161cc2576d9b9b4307248e48db66f2cc112e2b67f049e4"],["research/artifacts/ed_v993_dec17/test_inputs.json","15026d708dd672c67efa269d6d5f04ab452fae9e70794f4c0b923444508a341e"],["research/artifacts/ed_v981_dec17/memory95.npz","9fc855aab3879183560ed66b5969424d1d7b3912bec0e48412be4b70f9167357"],["research/artifacts/ed_v982_dec17/all.npz","a7cb45417801f6ca28b4fbbc8bfb9c81b1edcb3b62ac5d07ae665ed1102f02ee"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=0,updates=0,deadline_seconds=120,task="Independent inference of 32 author-written contexts. All sites and all noun or verb senses. No prompts, labels, targets, optimizer or adaptation. Two CPU calls including deterministic repeat.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])