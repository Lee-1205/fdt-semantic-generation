import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1152_dec17'
worker=P/'scripts/check_ed_v1152.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/clause_ed_v1152.py',P/'scripts/read_ed_v1147.py',P/'scripts/project_ed_v1136.py',P/'scripts/spelling_ed_v1120.py',P/'scripts/realize_ed_v1137.py',P/'scripts/packet_ed_v1150.py']}
for path,d in [["research/artifacts/ed_v1114_dec17/vocab.json", "c67e364fe1a3cedf6255a27e5886db785d733710f71fc101f71963900ab39062"], ["research/artifacts/ed_v1119_dec17/split.npz", "e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"], ["research/artifacts/ed_v1119_dec17/lemma.npz", "f3055182541624897b04a123dd29139b5ee6c3448bb0b95c40c21b589c3c377d"], ["research/artifacts/ed_v1119_dec17/spell.json", "b1c734bce8590141d6ae3f64b180a391e9eb4cb577dc71ddd7fda58979f73fe0"], ["research/artifacts/ed_v1140_dec17/decoder.npz", "12ef5d3e74f0fec10076cdd108f3ffef40505b8f00d9fb4bedffffd06b297c7c"], ["research/artifacts/ed_v1150_dec17/layout.npz", "ac4586cba7a14c6cf9eb5683509f8a78ef5f7a2aea882eafa7f4f7841feaf0e5"], ["research/artifacts/ed_v1151_dec17/dev.npz", "4d76ff01bf94a55b6c2bb8ebbdd94425669488b7c8de9120c0fde6993dd99a9e"], ["research/artifacts/ed_v1151_dec17/dev_control.npz", "278b16a1ae910f5c728e2c5b5ce9f83bde140947d951e20b9e6586955e3c6a4d"], ["research/artifacts/ed_v1151_dec17/transfer.npz", "e39ca648a55a826ea9bfe5731b3db3f9980ff6db683bae50ee8536dba867b03b"], ["research/artifacts/ed_v1151_dec17/transfer_control.npz", "e755d2c74e7a263b404aedbc83440c109e365bf9d2135fe81af7ceec08b600ca"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=18,solve_cap=0,updates=0,deadline_seconds=120,task="Decode two numeric-only event panels including modifiers. Alias removal and cross-event within-kind intervention. Six runs of three lexical heads.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
