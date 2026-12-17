import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1144_dec17'
worker=P/'scripts/check_ed_v1144.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',]}
for path,d in [["research/artifacts/ed_v1093_dec17/train_words.json", "746913f85df0b9a84d5d11f9f99d3cd85f9e895cad731dcb8f26f895d24338fb"], ["research/artifacts/ed_v1093_dec17/train_docs.json", "3c8e0bde352eb877f3f0592269db42e963eccecc18ec5dafcd1e713892b82ea1"], ["research/artifacts/ed_v1114_dec17/train.npz", "4f8b0b2345ced54cee1673da63a59ce3879b02e28c82fc19a550fb510c2c3d78"], ["research/artifacts/ed_v1113_dec17/train.npz", "879ffd112a09aefc090cdedc400b550ad3bd67b2be7a4f4c76ae6e11515ba4b5"], ["research/artifacts/ed_v1113_dec17/dev.npz", "82072f0fea7c16e598fe803cddb34a0dc26df454e77ee2a7243e8cb3f6096b60"], ["research/artifacts/ed_v1121_dec17/held.npz", "3a539799f8a289f1b8b75f91c1b398f79a453e875c444a52f44d1b37e9663316"], ["research/artifacts/ed_v1124_dec17/dev.npz", "bd9ad5c128b79dcd3f667d3147a8123ea3df100b0d230c4a7da16170ecba265d"], ["research/artifacts/ed_v1124_dec17/transfer.npz", "bd06b9ff9e807090c6b75d988f81d2c50de36df0d3dd7ec69b0126b2c08f602d"], ["research/artifacts/ed_v1129_dec17/dev_role.npz", "8651d57af27953bcf2238d6bad4746ad528e33a51739375c6658f545702fee5a"], ["research/artifacts/ed_v1129_dec17/transfer_role.npz", "b1b71a903d28aac9dd086195da81a12ca876902fbeb6894e3f7740cfb95f2d6f"], ["research/artifacts/ed_v1094_dec17/grammar.json", "2c3989ac1111e6ac8f223ff88f1e32212e6c42c2128a51a7dddb91a9d397a4d7"], ["research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-train.conllu", "6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Isolate training dependency targets, finite document order and preexisting distance errors. No inference or tuning.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
