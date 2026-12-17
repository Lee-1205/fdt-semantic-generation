import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1098_dec17'
worker=P/'scripts/check_ed_v1098.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/ed_memory_v512.py']}
for path,d in [["research/artifacts/ed_v1096_dec17/model.npz","d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"],["research/artifacts/ed_v1096_dec17/roots.json","ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v900_dec17/split.npz","407057955eab0776820f1351222f806d4edb507c9f2bb28e84e226b45f3eca23"],["research/artifacts/ed_v1097_dec17/web.npz","d852874e41e6cea2a496c746e93b47f17f52a535394d5cbc45fea0d601c66056"],["research/artifacts/ed_v1097_dec17/analysis.json","75b4532f02a0c19d1c66ef6f75fcb4fe452a54e4fe7f9c45dfa3d3587d72ccb8"],["research/artifacts/ed_v1097_dec17/natural.npz","d9010bb80e72c893d131e7ebcfe5a964a55598cb23b3d373870af343fa3a67d3"],["research/artifacts/ed_v915b_dec17/contrasts.npz","cf720f4c8842a0b61bd1fb670214267f86398e376a0424109bbad38c77b0bb00"],["research/artifacts/ed_v946c_dec17/choice.npz","f3e75a82dc0d184fc7b64aed8ca07b187a61d2545a0900e724168f50386e4fd5"],["research/artifacts/ed_v1094_dec17/grammar.json","2c3989ac1111e6ac8f223ff88f1e32212e6c42c2128a51a7dddb91a9d397a4d7"],["research/artifacts/ed_v1093_dec17/dev_words.json","45fc218d9677426ec2c93077a95b134cebf4c77f71e9c85c0c27ce2221c96dbd"],["research/artifacts/ed_v1093_dec17/dev_tags.json","b7ee964654c36be6e6c5b5d96dcb19fa1cded87ddc1f219bc76d22e6cf0b83a7"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Independent all-word scoring and matched transfers. No per-word conditioning, inference or updates.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])