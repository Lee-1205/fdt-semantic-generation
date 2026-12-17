import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1123_dec17'
worker=P/'scripts/check_ed_v1123.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/spelling_ed_v1120.py']}
for path,d in [["research/artifacts/ed_v1115_dec17/decoder.npz","6741e517895498fd58d272c63f5a3fdfc1c2a9466dcb0fcb2f91ac23d0985604"],["research/artifacts/ed_v1119_dec17/spell.json","b1c734bce8590141d6ae3f64b180a391e9eb4cb577dc71ddd7fda58979f73fe0"],["research/artifacts/ed_v1119_dec17/lemma.npz","f3055182541624897b04a123dd29139b5ee6c3448bb0b95c40c21b589c3c377d"],["research/artifacts/ed_v1119_dec17/split.npz","e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"],["research/artifacts/ed_v1122_dec17/positions.npz","eaf4789a02ce5888b57cda632ee423fc964a59787d037b502ed178c4f7464520"],["research/artifacts/ed_v1122_dec17/signed.npz","9bb5da36165116ac7b0e4c16779454ea46473fb722e6a7512ae0b47bcbbd56c7"],["research/artifacts/ed_v1116_dec17/positions.npz","675a2eb44d0236b407d9d676f226a7515dbdd3a96fe9697bbce042ad0e6d9298"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=21,solve_cap=0,updates=0,deadline_seconds=120,task="Fixed English outputs on separate document panel before scoring. Twenty batched readout passes plus one development channel control. Never read gold.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])