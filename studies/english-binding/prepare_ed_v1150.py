import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1150_dec17'
worker=P/'scripts/check_ed_v1150.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/packet_ed_v1150.py']}
for path,d in [["research/artifacts/ed_v1093_dec17/train_words.json", "746913f85df0b9a84d5d11f9f99d3cd85f9e895cad731dcb8f26f895d24338fb"], ["research/artifacts/ed_v1093_dec17/train_tags.json", "8e1a595613c7c7cdbd10c24c0136da74bc9789fdf97457e8447563471f72f76e"], ["research/artifacts/ed_v1113_dec17/train.npz", "879ffd112a09aefc090cdedc400b550ad3bd67b2be7a4f4c76ae6e11515ba4b5"], ["research/artifacts/ed_v1144_dec17/train.npz", "aee382b4d9656a7b13618e4224066b5d4f39ef3be7effc6db994b64633ab4ead"], ["research/artifacts/ed_v1144_dec17/classes.json", "7f047f2980fa9c4a5993c3c546d1564384b3bb36ebaebd971964caf651801af2"], ["research/artifacts/ed_v1114_dec17/train.npz", "4f8b0b2345ced54cee1673da63a59ce3879b02e28c82fc19a550fb510c2c3d78"], ["research/artifacts/ed_v1096_dec17/roots.json", "ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=0,updates=0,deadline_seconds=120,task="Fit modifier order from TRAIN relations only. Learn alias when nonalphabetic input has at least ten examples and a unique represented root. Reverse-order check.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
