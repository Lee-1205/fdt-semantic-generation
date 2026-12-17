import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1166_dec17'
worker=P/'scripts/check_ed_v1166.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/lexical_ed_v1166.py',P/'scripts/residual_ed_v1165.py',P/'scripts/pool_ed_v1139.py',P/'scripts/morph_ed_v1094.py',P/'scripts/components_ed_v1096.py']}
for path,d in [["research/artifacts/ed_v1165_dec17/codes.npz", "96b72a775dc600470eb28f58089f04a5921da6ce3924cb844fa551a596d90e2e"], ["research/artifacts/ed_v1113_dec17/bank.npz", "829bb942a48c8c50b5bc189b88fc4ad9a67a6c33bf152d63eca32b1d176990ed"], ["research/artifacts/ed_v1096_dec17/roots.json", "ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"], ["research/artifacts/ed_v1094_dec17/grammar.json", "2c3989ac1111e6ac8f223ff88f1e32212e6c42c2128a51a7dddb91a9d397a4d7"], ["research/artifacts/ed_v1119_dec17/spell.json", "b1c734bce8590141d6ae3f64b180a391e9eb4cb577dc71ddd7fda58979f73fe0"], ["research/artifacts/ed_v1093_dec17/train_words.json", "746913f85df0b9a84d5d11f9f99d3cd85f9e895cad731dcb8f26f895d24338fb"], ["research/artifacts/ed_v1093_dec17/train_tags.json", "8e1a595613c7c7cdbd10c24c0136da74bc9789fdf97457e8447563471f72f76e"], ["research/artifacts/ed_v1145_dec17/fit.npz", "b8f4a01b53929d93f4587f1821b7c9fe3f4b87c38ce43d014a682e254895c572"], ["research/artifacts/ed_v1114_dec17/train.npz", "4f8b0b2345ced54cee1673da63a59ce3879b02e28c82fc19a550fb510c2c3d78"], ["research/artifacts/ed_v1144_dec17/train.npz", "aee382b4d9656a7b13618e4224066b5d4f39ef3be7effc6db994b64633ab4ead"], ["research/artifacts/ed_v1144_dec17/classes.json", "7f047f2980fa9c4a5993c3c546d1564384b3bb36ebaebd971964caf651801af2"], ["research/artifacts/ed_v1119_dec17/split.npz", "e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=3,solve_cap=0,updates=0,deadline_seconds=120,task="Refit two lexical statistics on TRAIN with residual prior only. Estimate high-specificity bare adjunct prototypes from train relations. Preserve grammar and context.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
