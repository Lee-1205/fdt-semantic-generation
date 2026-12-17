import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1148_dec17'
worker=P/'scripts/check_ed_v1148.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/read_ed_v1147.py',P/'scripts/project_ed_v1136.py',P/'scripts/spelling_ed_v1120.py',P/'scripts/realize_ed_v1137.py']}
for path,d in [["research/artifacts/ed_v1114_dec17/vocab.json", "c67e364fe1a3cedf6255a27e5886db785d733710f71fc101f71963900ab39062"], ["research/artifacts/ed_v1119_dec17/split.npz", "e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"], ["research/artifacts/ed_v1119_dec17/lemma.npz", "f3055182541624897b04a123dd29139b5ee6c3448bb0b95c40c21b589c3c377d"], ["research/artifacts/ed_v1119_dec17/spell.json", "b1c734bce8590141d6ae3f64b180a391e9eb4cb577dc71ddd7fda58979f73fe0"], ["research/artifacts/ed_v1140_dec17/decoder.npz", "12ef5d3e74f0fec10076cdd108f3ffef40505b8f00d9fb4bedffffd06b297c7c"], ["research/artifacts/ed_v1145_dec17/dev.npz", "debbfa02b7693c3d32f90ec054bfe9a418db44d57f32ab023cdc7ce443d21ffb"], ["research/artifacts/ed_v1145_dec17/dev_extra.npz", "da80290e0c9f9098da5f0b4a0dd9abbf7aa81fa11783825c44e06f4f9617c769"], ["research/artifacts/ed_v1145_dec17/transfer.npz", "31a1e7be1a72b5562327ae8b413e458dede0c825a0a0e306bd6234f169ab9666"], ["research/artifacts/ed_v1145_dec17/transfer_extra.npz", "412ca1d7f9886af589028b3a1f1a4ce697740b17f3c97f565141be50c52e3213"], ["research/artifacts/ed_v1145_dec17/swap.npz", "09965c6ba9f1fb2c34faf773d242b2ca950fd26140c3970102d0882036091471"], ["research/artifacts/ed_v1145_dec17/swap_extra.npz", "f612f2de78e04e2489a338b1cc1d939fa41f2f697853bfb0a2e19e3dd2cb984e"], ["research/artifacts/ed_v1133_dec17/index.npz", "1e9b34f8dcf9f3b184f8ac571cd1e4be012e1ed6bdba389f15fac083d506b254"], ["research/artifacts/ed_v1129_dec17/dev_role.npz", "8651d57af27953bcf2238d6bad4746ad528e33a51739375c6658f545702fee5a"], ["research/artifacts/ed_v1129_dec17/transfer_role.npz", "b1b71a903d28aac9dd086195da81a12ca876902fbeb6894e3f7740cfb95f2d6f"], ["runs/ed_v1146_dec17/roles.npz", "56f375374242dc411bac7ca76bf86549602e8e520436a3f51c9845311f9ad353"], ["runs/ed_v1146_dec17/tree.npz", "3cb49da9c0b5ea44fc47198b9b04bed9eb113637692f8026bec07fecf5352039"], ["runs/ed_v1146_dec17/plan.json", "ecbd72f1144e8303a93c19b4e27845328a4038b2a6213ba890954aea80e06cbf"], ["runs/ed_v1146_dec17/result.json", "60cbdc409df977673cc08c74ce38340eccfa45dea47d9355d3ccdbe9c5aa57c5"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=42,solve_cap=0,updates=0,deadline_seconds=120,task="Keep the guard clock local to the wrapper. 24 role choices, 6 expression batches times three readouts. Old projections to be independently checked.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
