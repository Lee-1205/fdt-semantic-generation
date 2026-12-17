import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1133_dec17'
worker=P/'scripts/check_ed_v1133.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/web_ed_v1113.py',P/'scripts/combine_ed_v1097.py',P/'scripts/morph_ed_v1094.py',P/'scripts/components_ed_v1096.py',P/'scripts/event_ed_v1115.py',P/'scripts/read_ed_v1102.py',P/'scripts/order_ed_v1129.py']}
for path,d in [["research/artifacts/ed_v1132_dec17/words.json","37b257ef0d19001e91b5cd81ed2a6a094db65caabcf8a3a61cc52d12158af86c"],["research/artifacts/ed_v1094_dec17/grammar.json","2c3989ac1111e6ac8f223ff88f1e32212e6c42c2128a51a7dddb91a9d397a4d7"],["research/artifacts/ed_v1096_dec17/model.npz","d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"],["research/artifacts/ed_v1096_dec17/roots.json","ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"],["research/artifacts/ed_v1125_dec17/weights.npz","f0bc4a8f2005f8d279632119872b07d0719928f859b1ae4061d676d1464d7422"],["research/artifacts/ed_v1128_dec17/gate.npz","ae0cc12adbdfffd14dc154a42ea673a3c66f26f2c7849034d6ae80a5218667b7"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=4,solve_cap=0,updates=0,deadline_seconds=120,task="Blind randomized input role swap challenge. Four stages with frozen features, event binding plus repeat. No pair list or gold.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])