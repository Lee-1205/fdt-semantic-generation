import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1120_dec17'
worker=P/'scripts/check_ed_v1120.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/spelling_ed_v1120.py']}
for path,d in [["research/artifacts/ed_v1119_dec17/spell.json","b1c734bce8590141d6ae3f64b180a391e9eb4cb577dc71ddd7fda58979f73fe0"],["research/artifacts/ed_v1119_dec17/lemma.npz","f3055182541624897b04a123dd29139b5ee6c3448bb0b95c40c21b589c3c377d"],["research/artifacts/ed_v1119_dec17/split.npz","e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"],["research/artifacts/ed_v1116_dec17/positions.npz","675a2eb44d0236b407d9d676f226a7515dbdd3a96fe9697bbce042ad0e6d9298"],["research/artifacts/ed_v1116_dec17/signed.npz","fc8a8125829487d1e6b76e8073db2b478fa57108c0a7457b4b52454a8f9d700c"],["research/artifacts/ed_v1116_dec17/sym.npz","c225c99ffea96ec9a07a06e0a9a379168c31e8f4140416536728087d9bc896ed"],["research/artifacts/ed_v1116_dec17/grammar.npz","a397c1bacff3b445765209e3e5c000764207b3ca402014af0c8cd468813433b6"],["research/artifacts/ed_v1116_dec17/flip.npz","3c5795f60011891f4520e95d0cbb7c06e34f09f73e5b5d6e714a21d1f9ccf35d"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=18,solve_cap=0,updates=0,deadline_seconds=120,task="Two independent English outputs from packets only, grammar-conditioned and lemma with learned edits. Nine passes through each including ablations.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])