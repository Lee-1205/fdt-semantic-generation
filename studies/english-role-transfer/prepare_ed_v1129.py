import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1129_dec17'
worker=P/'scripts/check_ed_v1129.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/event_ed_v1115.py',P/'scripts/read_ed_v1102.py',P/'scripts/order_ed_v1129.py']}
for path,d in [["research/artifacts/ed_v1128_dec17/gate.npz","ae0cc12adbdfffd14dc154a42ea673a3c66f26f2c7849034d6ae80a5218667b7"],["research/artifacts/ed_v1125_dec17/weights.npz","f0bc4a8f2005f8d279632119872b07d0719928f859b1ae4061d676d1464d7422"],["research/artifacts/ed_v1113_dec17/bank.npz","829bb942a48c8c50b5bc189b88fc4ad9a67a6c33bf152d63eca32b1d176990ed"],["research/artifacts/ed_v1113_dec17/dev.npz","82072f0fea7c16e598fe803cddb34a0dc26df454e77ee2a7243e8cb3f6096b60"],["research/artifacts/ed_v1121_dec17/held.npz","3a539799f8a289f1b8b75f91c1b398f79a453e875c444a52f44d1b37e9663316"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=8,solve_cap=0,updates=0,deadline_seconds=120,task="One independent fronting threshold. Same two panels and unchanged weights. Four state and four route passes including prefix checks.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])