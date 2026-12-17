import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1151_dec17'
worker=P/'scripts/check_ed_v1151.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/packet_ed_v1150.py',P/'scripts/read_ed_v1102.py']}
for path,d in [["runs/ed_v1146_dec17/tree.npz", "3cb49da9c0b5ea44fc47198b9b04bed9eb113637692f8026bec07fecf5352039"], ["research/artifacts/ed_v1144_dec17/classes.json", "7f047f2980fa9c4a5993c3c546d1564384b3bb36ebaebd971964caf651801af2"], ["research/artifacts/ed_v1150_dec17/aliases.json", "e95d066085b0157324026add77194f2be7dcda73731fdc6c3f5600b4ca5cd511"], ["research/artifacts/ed_v1096_dec17/roots.json", "ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"], ["research/artifacts/ed_v1096_dec17/model.npz", "d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"], ["research/artifacts/ed_v1093_dec17/dev_words.json", "45fc218d9677426ec2c93077a95b134cebf4c77f71e9c85c0c27ce2221c96dbd"], ["research/artifacts/ed_v1121_dec17/words.json", "a2a0c28a0ff58ca75aeb6912ca2c45f5fb14dbd9debf06fede08d9418304d3d1"], ["research/artifacts/ed_v1145_dec17/dev.npz", "debbfa02b7693c3d32f90ec054bfe9a418db44d57f32ab023cdc7ce443d21ffb"], ["research/artifacts/ed_v1145_dec17/dev_extra.npz", "da80290e0c9f9098da5f0b4a0dd9abbf7aa81fa11783825c44e06f4f9617c769"], ["research/artifacts/ed_v1148_dec17/dev.npz", "6d55bef0d123ab158d8cf2a69878923061401ed086544cb525643db4743bc0d4"], ["research/artifacts/ed_v1145_dec17/transfer.npz", "31a1e7be1a72b5562327ae8b413e458dede0c825a0a0e306bd6234f169ab9666"], ["research/artifacts/ed_v1145_dec17/transfer_extra.npz", "412ca1d7f9886af589028b3a1f1a4ce697740b17f3c97f565141be50c52e3213"], ["research/artifacts/ed_v1148_dec17/transfer.npz", "89b174c9161adee71bc876042f771ffc5f6860197ab77984c716105da486d6f8"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=4,solve_cap=0,updates=0,deadline_seconds=120,task="Two predicted dependency panels, two independent boundary checks. Exclude text, source positions and evaluation annotations from modifier packets.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
