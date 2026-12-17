import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1171_dec17'
worker=P/'scripts/check_ed_v1171.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/model_ed_v1146.py',P/'scripts/combine_ed_v1097.py',P/'scripts/components_ed_v1096.py',P/'scripts/morph_ed_v1094.py',P/'scripts/event_ed_v1115.py',P/'scripts/pool_ed_v1139.py',P/'scripts/read_ed_v1102.py',P/'scripts/packet_ed_v1150.py',P/'scripts/order_ed_v1155.py',P/'scripts/read_ed_v1147.py',P/'scripts/project_ed_v1136.py',P/'scripts/spelling_ed_v1120.py',P/'scripts/realize_ed_v1137.py',P/'scripts/lexical_ed_v1166.py',P/'scripts/residual_ed_v1165.py',P/'scripts/web_ed_v1160.py']}
for path,d in [["research/artifacts/ed_v1094_dec17/grammar.json", "2c3989ac1111e6ac8f223ff88f1e32212e6c42c2128a51a7dddb91a9d397a4d7"], ["research/artifacts/ed_v1096_dec17/model.npz", "d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"], ["research/artifacts/ed_v1096_dec17/roots.json", "ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"], ["research/artifacts/ed_v1140_dec17/pool.npz", "91e97f9ee872713ad2bce8a7b4ffb3b6a575a262ab8f53f38444ad9f2b6e92b5"], ["research/artifacts/ed_v1140_dec17/keys.json", "e71c5b23c97f0354b46f83b3b6fcdaaa1867fdc8f74a76d5f6da4822c654a603"], ["research/artifacts/ed_v1150_dec17/aliases.json", "e95d066085b0157324026add77194f2be7dcda73731fdc6c3f5600b4ca5cd511"], ["research/artifacts/ed_v1144_dec17/classes.json", "7f047f2980fa9c4a5993c3c546d1564384b3bb36ebaebd971964caf651801af2"], ["research/artifacts/ed_v1155_dec17/learned.npz", "2ae2dec9a5ec9495f6c97b762b1ae7255f24b019a160dc4879a8e593459c7558"], ["runs/ed_v1146_dec17/tree_1932.pt", "f74d6c11f8e54a0b326bdb5386a2dbfd5e987e4347618507edb5eba43554b048"], ["research/artifacts/ed_v1165_dec17/codes.npz", "96b72a775dc600470eb28f58089f04a5921da6ce3924cb844fa551a596d90e2e"], ["research/artifacts/ed_v1166_dec17/adjunct.npz", "1ce5a3af22c7f35cde72fa8965d0856ad49357b1a008670a074befe013db44bc"], ["research/artifacts/ed_v1113_dec17/bank.npz", "829bb942a48c8c50b5bc189b88fc4ad9a67a6c33bf152d63eca32b1d176990ed"], ["research/artifacts/ed_v1170_dec17/source.json", "3d5735408e89f2940c2827420a2f543dcb1cac0fc683e41329adfd27e4a59e70"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=56,solve_cap=0,updates=0,deadline_seconds=120,task="Frozen source-only second test. Max 50 batches including optional coordinations, one encode plus four polarity and one adjunct projections.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
