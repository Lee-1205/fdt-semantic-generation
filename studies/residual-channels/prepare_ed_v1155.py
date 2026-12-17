import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1155_dec17'
worker=P/'scripts/check_ed_v1155.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/packet_ed_v1150.py',P/'scripts/order_ed_v1155.py']}
for path,d in [["research/artifacts/ed_v1093_dec17/train_words.json", "746913f85df0b9a84d5d11f9f99d3cd85f9e895cad731dcb8f26f895d24338fb"], ["research/artifacts/ed_v1093_dec17/train_docs.json", "3c8e0bde352eb877f3f0592269db42e963eccecc18ec5dafcd1e713892b82ea1"], ["research/artifacts/ed_v1145_dec17/fit.npz", "b8f4a01b53929d93f4587f1821b7c9fe3f4b87c38ce43d014a682e254895c572"], ["research/artifacts/ed_v1114_dec17/train.npz", "4f8b0b2345ced54cee1673da63a59ce3879b02e28c82fc19a550fb510c2c3d78"], ["research/artifacts/ed_v1144_dec17/train.npz", "aee382b4d9656a7b13618e4224066b5d4f39ef3be7effc6db994b64633ab4ead"], ["research/artifacts/ed_v1144_dec17/classes.json", "7f047f2980fa9c4a5993c3c546d1564384b3bb36ebaebd971964caf651801af2"], ["research/artifacts/ed_v1150_dec17/layout.npz", "ac4586cba7a14c6cf9eb5683509f8a78ef5f7a2aea882eafa7f4f7841feaf0e5"], ["research/artifacts/ed_ewt_r217_dec15/en_ewt-ud-train.conllu", "6fe5692f2e02198262483daba0626efe346dd19f0ce6c3ee7728b08af9b90a9c"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=3,solve_cap=0,updates=0,deadline_seconds=120,task="Estimate order by three categorical constructions and learned polarity. One training panel and reversed recount. No change to underlying weights.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
