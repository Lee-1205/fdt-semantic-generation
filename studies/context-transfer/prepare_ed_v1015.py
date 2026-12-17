import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1015_dec17'
worker=P/'scripts/check_ed_v1015.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1013_dec17/test.npz","6a34db7cf027210de4cc4e141bb2736ec241eeeb9cdd2bea726ca14663c86afd"],["research/artifacts/ed_v1013_dec17/fresh.npz","310e8756ddba0377a4b511b3438c3826e05362f848d0c1343f65b0146ad73a7e"],["research/artifacts/ed_v1013_dec17/natural.npz","2063694fe1bab395d5fe89bf64694fa181d4337ee059c66b8fa99dc6ae932b91"],["research/artifacts/ed_v1013_dec17/basis.npz","0c8dbcd351d8e9ce3ecc5bd34c083a6fdb45b7240acde4d04403fd6b9e0dc919"],["research/artifacts/ed_v1012_dec17/control.npz","7a9a47eeb2a4bc1f50661781a37bdf7b638e941f23834ccf8e8782a772244633"],["research/artifacts/ed_v1009_dec17/evaluation.npz","299826b414e078db42901ed23a19669966e1d881a22ba201fb3bc325280c66ef"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v946c_dec17/choice.npz","f3e75a82dc0d184fc7b64aed8ca07b187a61d2545a0900e724168f50386e4fd5"],["research/artifacts/ed_v1009_dec17/english.json","379ac830c7e146ec3a7b4166e30fa63ef1d99f7b8807b4567ecdc4c6d3ecf3c5"],["runs/ed_v1010_dec17/graph.npz","5b67e4684a9fa033463058603c02e09a534c34069783083d9a42f7474ca31f10"],["runs/ed_v1010_dec17/joint.npz","bd490f56e41585af3bf16bf7c929facff7387ded89b1ce43b5dc08b8164da84d"],["research/artifacts/ed_v1011_dec17/readout.json","59e3fd067d947849fc68dee73716b77feb159bfa10a273133ade0f98ec68acb3"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Separate scoring of natural contexts compared with swapped numeric packets and held h. Count eligible rows with no source candidates as errors. Explicit coverage and device disagreement.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])