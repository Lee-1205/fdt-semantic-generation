import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1145_dec17'
worker=P/'scripts/check_ed_v1145.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/event_ed_v1115.py',P/'scripts/pool_ed_v1139.py',P/'scripts/morph_ed_v1094.py',P/'scripts/read_ed_v1102.py']}
for path,d in [["research/artifacts/ed_v1113_dec17/bank.npz", "829bb942a48c8c50b5bc189b88fc4ad9a67a6c33bf152d63eca32b1d176990ed"], ["research/artifacts/ed_v1094_dec17/grammar.json", "2c3989ac1111e6ac8f223ff88f1e32212e6c42c2128a51a7dddb91a9d397a4d7"], ["research/artifacts/ed_v1140_dec17/keys.json", "e71c5b23c97f0354b46f83b3b6fcdaaa1867fdc8f74a76d5f6da4822c654a603"], ["research/artifacts/ed_v1140_dec17/pool.npz", "91e97f9ee872713ad2bce8a7b4ffb3b6a575a262ab8f53f38444ad9f2b6e92b5"], ["research/artifacts/ed_v1113_dec17/train.npz", "879ffd112a09aefc090cdedc400b550ad3bd67b2be7a4f4c76ae6e11515ba4b5"], ["research/artifacts/ed_v1113_dec17/dev.npz", "82072f0fea7c16e598fe803cddb34a0dc26df454e77ee2a7243e8cb3f6096b60"], ["research/artifacts/ed_v1121_dec17/held.npz", "3a539799f8a289f1b8b75f91c1b398f79a453e875c444a52f44d1b37e9663316"], ["research/artifacts/ed_v1133_dec17/positions.npz", "53aab87a5627dc3981836fdb54859cbf5aec874be1f8e2fea672b248f8fb5ab0"], ["research/artifacts/ed_v1133_dec17/index.npz", "1e9b34f8dcf9f3b184f8ac571cd1e4be012e1ed6bdba389f15fac083d506b254"], ["research/artifacts/ed_v1133_dec17/vectors.npz", "ca4197e220a6cfc5dcc07738de3720528c268e7c7a8ffbcb1565511c2b520f34"], ["research/artifacts/ed_v1093_dec17/dev_words.json", "45fc218d9677426ec2c93077a95b134cebf4c77f71e9c85c0c27ce2221c96dbd"], ["research/artifacts/ed_v1121_dec17/words.json", "a2a0c28a0ff58ca75aeb6912ca2c45f5fb14dbd9debf06fede08d9418304d3d1"], ["research/artifacts/ed_v1132_dec17/words.json", "37b257ef0d19001e91b5cd81ed2a6a094db65caabcf8a3a61cc52d12158af86c"], ["research/artifacts/ed_v1129_dec17/dev_role.npz", "8651d57af27953bcf2238d6bad4746ad528e33a51739375c6658f545702fee5a"], ["research/artifacts/ed_v1129_dec17/dev_output.npz", "07c745524393b0128c64445fa88e0670d89442fa1e391e4034f68a7d50f4171d"], ["research/artifacts/ed_v1129_dec17/transfer_role.npz", "b1b71a903d28aac9dd086195da81a12ca876902fbeb6894e3f7740cfb95f2d6f"], ["research/artifacts/ed_v1129_dec17/transfer_output.npz", "c8767b3737c078af5b54b503452f13ecb403f2d9f50b85c41d8df88556129ead"], ["research/artifacts/ed_v1141_dec17/dev.npz", "ccb6d7bf3180312c512e975c65fefd4334e027f0feb80ce216bca1cf360fd22c"], ["research/artifacts/ed_v1141_dec17/transfer.npz", "31c7e01e4e06bea062674c440dfcbe76a0b8acc3b915bb0f8de7b48c941cb518"], ["research/artifacts/ed_v1141_dec17/swap.npz", "32d63937ded52a2ea4a75ecebe9c01a59e6e29cad438ac30bab17942eb7b7b16"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=3,solve_cap=0,updates=0,deadline_seconds=120,task="Only fixed morphology and numeric P,C and offsets exported to the role learner. Held labels absent. Supplementary vectors separately fenced for readout.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
