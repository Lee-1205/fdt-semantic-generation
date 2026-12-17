import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1156_dec17'
worker=P/'scripts/check_ed_v1156.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/order_ed_v1155.py',P/'scripts/packet_ed_v1150.py']}
for path,d in [["research/artifacts/ed_v1155_dec17/learned.npz", "2ae2dec9a5ec9495f6c97b762b1ae7255f24b019a160dc4879a8e593459c7558"], ["research/artifacts/ed_v1150_dec17/layout.npz", "ac4586cba7a14c6cf9eb5683509f8a78ef5f7a2aea882eafa7f4f7841feaf0e5"], ["research/artifacts/ed_v1151_dec17/dev.npz", "4d76ff01bf94a55b6c2bb8ebbdd94425669488b7c8de9120c0fde6993dd99a9e"], ["research/artifacts/ed_v1151_dec17/dev_audit.npz", "989552196129fba21097ae5c5356b62fc088516a8754222d9a95dc7975632690"], ["research/artifacts/ed_v1152_dec17/dev.json", "da99682f841152fa11c1d33bfea3085fd36e61a53cd382a2b4c5dcdfb3ba8e89"], ["research/artifacts/ed_v1151_dec17/transfer.npz", "e39ca648a55a826ea9bfe5731b3db3f9980ff6db683bae50ee8536dba867b03b"], ["research/artifacts/ed_v1151_dec17/transfer_audit.npz", "c957ec5f01dc60d45064ccc37575f96639a7d5e895621a5bd03dba83c035333c"], ["research/artifacts/ed_v1152_dec17/transfer.json", "8ddce1c14609fe41eb3d10d01c91330097139604ac80793b020e41245fb8dd33"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=18,solve_cap=0,updates=0,deadline_seconds=120,task="Encode predicted grammatical attributes on observed panels. Decode with fixed words and seven control settings, no source sites in output logic.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
