import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1164_dec17'
worker=P/'scripts/check_ed_v1164.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/read_ed_v1147.py',P/'scripts/order_ed_v1155.py',P/'scripts/packet_ed_v1150.py',P/'scripts/project_ed_v1136.py',P/'scripts/spelling_ed_v1120.py',P/'scripts/realize_ed_v1137.py',P/'scripts/lex_ed_v1164.py',P/'scripts/components_ed_v1096.py']}
for path,d in [["research/artifacts/ed_v1114_dec17/vocab.json", "c67e364fe1a3cedf6255a27e5886db785d733710f71fc101f71963900ab39062"], ["research/artifacts/ed_v1119_dec17/split.npz", "e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"], ["research/artifacts/ed_v1119_dec17/lemma.npz", "f3055182541624897b04a123dd29139b5ee6c3448bb0b95c40c21b589c3c377d"], ["research/artifacts/ed_v1119_dec17/spell.json", "b1c734bce8590141d6ae3f64b180a391e9eb4cb577dc71ddd7fda58979f73fe0"], ["research/artifacts/ed_v1140_dec17/decoder.npz", "12ef5d3e74f0fec10076cdd108f3ffef40505b8f00d9fb4bedffffd06b297c7c"], ["research/artifacts/ed_v1150_dec17/layout.npz", "ac4586cba7a14c6cf9eb5683509f8a78ef5f7a2aea882eafa7f4f7841feaf0e5"], ["research/artifacts/ed_v1155_dec17/learned.npz", "2ae2dec9a5ec9495f6c97b762b1ae7255f24b019a160dc4879a8e593459c7558"], ["research/artifacts/ed_v1161_dec17/packet.npz", "a31363471fc7e3f6a77a3551896c6f6c3e1a19749a5ca282361ec5df08e12190"], ["research/artifacts/ed_v1163_dec17/projection.npz", "38886f7af943f96f1127c3c1193c08771773b45d4e1178ede9f867976e661ead"], ["research/artifacts/ed_v900_dec17/keys.json", "92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"], ["research/artifacts/ed_v1096_dec17/model.npz", "d1febf974b658b25b3092c1e06b3f62772a7adafb9e5139b4c7a38deefcd9e94"], ["research/artifacts/ed_v1096_dec17/roots.json", "ee33e8988582ea7399bf54e7073b9b492fe5837fd6191d61ad001abb79eb191d"], ["research/artifacts/ed_v1162_dec17/lexical.json", "d1765a76c9abe54993be376b685b388cc08948e30b1ad82b1dfe207e7a00fbbd"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=4,solve_cap=0,updates=0,deadline_seconds=120,task="Calibrate lexical projection on EWT TRAIN roots not used for linear solve, then apply once to numerical clauses with two output thresholds.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
