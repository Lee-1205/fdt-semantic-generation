import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1011_dec17'
worker=P/'scripts/check_ed_v1011.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1009_dec17/evaluation.npz","299826b414e078db42901ed23a19669966e1d881a22ba201fb3bc325280c66ef"],["research/artifacts/ed_v1009_dec17/order.npz","d6f48b95f56d7e2dcfee0d1e4ed0e53cd9d89d2dc5e4e4413470e718bfebf04a"],["research/artifacts/ed_v1009_dec17/english.json","379ac830c7e146ec3a7b4166e30fa63ef1d99f7b8807b4567ecdc4c6d3ecf3c5"],["research/artifacts/ed_v998_dec17/audit.json","31e51694f1b71046b9481e2e168e4bc31982a7d6b04b18e3087f9b5f6e13534f"],["research/artifacts/ed_v1007_dec17/test.json","338c6c94ca31f18024fe3b46a4bddaf5669f7352f3b2439bd32e35445f5ae443"],["research/artifacts/ed_v1007_dec17/fresh.json","dcf52357ecd744ac364c61bcf2b46d36ce4f7cd6e3046035499e0b330617e956"],["research/artifacts/ed_v974_dec17/details.json","ce7f01a71fe50f04ecd8bc2555a3443f40215e2fb91920333a4c6efb6fe42510"],["runs/ed_v1010_dec17/graph_432.pt","d2476bb2ff9f2accc792bde9827ce7be5f03318732d49622d0ab51d9adc88af7"],["runs/ed_v1010_dec17/graph_1728.pt","74b962bb606b1e8218c26ced9e6671b89522799e8b4e4a810f11461e3b06a317"],["runs/ed_v1010_dec17/graph.npz","5b67e4684a9fa033463058603c02e09a534c34069783083d9a42f7474ca31f10"],["runs/ed_v1010_dec17/joint_432.pt","089c36aee611609a96333f3745555cfa4dabbe00b76118b3e3c042eb1310085a"],["runs/ed_v1010_dec17/joint_1728.pt","1e603bdd9b58ef01208c02538c09c1bc425f37744ecfd8cd99bec187c5c68bbe"],["runs/ed_v1010_dec17/joint.npz","bd490f56e41585af3bf16bf7c929facff7387ded89b1ce43b5dc08b8164da84d"],["runs/ed_v1010_dec17/plan.json","f6a08a40947d9c6fafbb97804748443ce4df74bd6449b967e4ba08977ea1dd2b"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Reconcile checkpoint hashes and raw parent words after exit. Separate seen h, direct and held h tests.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])