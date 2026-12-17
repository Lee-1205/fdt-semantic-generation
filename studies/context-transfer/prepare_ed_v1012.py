import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1012_dec17'
worker=P/'scripts/check_ed_v1012.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/carrier_ed_v1008.py']}
for path,d in [["research/artifacts/ed_v1008_dec17/basis.npz","9e48fdd626bd6ac823c640592a951a84d1fd9f0b3a3f2f6fdd7cc5cfa0354069"],["research/artifacts/ed_v945_dec17/predictions.npz","f70113a0eb956e27e8f234a70bb20506ba935c4f06d4de92057045221662646a"],["research/artifacts/ed_v999_dec17/corpus.npz","980b8b7dbb09c2fe110830086d72e675e4e3fb5506953987ef1c8413b099899a"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v994_dec17/scoped.npz","2b86da064e5680ac261a19b9c3571ec0b32a7b99459eaaf2759d48ac29f0c468"],["research/artifacts/ed_v1003_dec17/scoped.npz","b40136d8a556c98987e7613f43e71139dc9b4dc1061d57de37418ed009eafee3"],["research/artifacts/ed_v1006_dec17/test.npz","fdda3510de4ddb94a208a3c79951cf054f77bd07d01d0af2c2e6f7d966c37ed9"],["research/artifacts/ed_v1006_dec17/fresh.npz","ef3050c541f03e81399029b592b26b5f10308f89cd16161863bbeb727d8fba47"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Pre-score all mapped sites. Graph vs joint, fixed hybrid2 = majority posterior on >=5 train uses, and averaging logits. Same-spelling cyclic permutation control.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])