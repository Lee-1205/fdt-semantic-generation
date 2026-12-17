import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1142_dec17'
worker=P/'scripts/check_ed_v1142.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/realize_ed_v1137.py']}
for path,d in [["research/artifacts/ed_v1140_dec17/decoder.npz", "12ef5d3e74f0fec10076cdd108f3ffef40505b8f00d9fb4bedffffd06b297c7c"], ["research/artifacts/ed_v1114_dec17/vocab.json", "c67e364fe1a3cedf6255a27e5886db785d733710f71fc101f71963900ab39062"], ["research/artifacts/ed_v1136_dec17/dev.npz", "ecdf3e1c31581667ced9230b2c29b2b886fa6ebdaddab67fe6da69a3d7da4338"], ["research/artifacts/ed_v1136_dec17/transfer.npz", "d9d9709faf948bb3d3bcc78cb687cef06d64200c252a261ba7b1a2f682d83835"], ["research/artifacts/ed_v1136_dec17/swap.npz", "e820da3b6d554ea23c728e4f593bffc0963a45824f771219c3af4d451ec87f9d"], ["research/artifacts/ed_v1141_dec17/dev.npz", "ccb6d7bf3180312c512e975c65fefd4334e027f0feb80ce216bca1cf360fd22c"], ["research/artifacts/ed_v1141_dec17/transfer.npz", "31c7e01e4e06bea062674c440dfcbe76a0b8acc3b915bb0f8de7b48c941cb518"], ["research/artifacts/ed_v1141_dec17/swap.npz", "32d63937ded52a2ea4a75ecebe9c01a59e6e29cad438ac30bab17942eb7b7b16"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=18,solve_cap=0,updates=0,deadline_seconds=120,task="Three routes on frozen projections. Rotate recovered vectors or select by grammar alone given the same eligibility. Check order and preservation.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
