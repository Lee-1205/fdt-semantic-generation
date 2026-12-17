import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1172_dec17'
worker=P/'scripts/check_ed_v1172.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/read_ed_v1147.py',P/'scripts/order_ed_v1155.py',P/'scripts/packet_ed_v1150.py',P/'scripts/project_ed_v1136.py',P/'scripts/spelling_ed_v1120.py',P/'scripts/realize_ed_v1137.py',P/'scripts/lex_ed_v1164.py',P/'scripts/components_ed_v1096.py']}
for path,d in [["research/artifacts/ed_v1114_dec17/vocab.json", "c67e364fe1a3cedf6255a27e5886db785d733710f71fc101f71963900ab39062"], ["research/artifacts/ed_v1119_dec17/split.npz", "e66209cf63688c4498a46ad512661b19b62ef9e6c4cef87974c4d738b4d5dec6"], ["research/artifacts/ed_v1119_dec17/lemma.npz", "f3055182541624897b04a123dd29139b5ee6c3448bb0b95c40c21b589c3c377d"], ["research/artifacts/ed_v1119_dec17/spell.json", "b1c734bce8590141d6ae3f64b180a391e9eb4cb577dc71ddd7fda58979f73fe0"], ["research/artifacts/ed_v1140_dec17/decoder.npz", "12ef5d3e74f0fec10076cdd108f3ffef40505b8f00d9fb4bedffffd06b297c7c"], ["research/artifacts/ed_v1150_dec17/layout.npz", "ac4586cba7a14c6cf9eb5683509f8a78ef5f7a2aea882eafa7f4f7841feaf0e5"], ["research/artifacts/ed_v1155_dec17/learned.npz", "2ae2dec9a5ec9495f6c97b762b1ae7255f24b019a160dc4879a8e593459c7558"], ["research/artifacts/ed_v1163_dec17/projection.npz", "38886f7af943f96f1127c3c1193c08771773b45d4e1178ede9f867976e661ead"], ["research/artifacts/ed_v1165_dec17/maps.npz", "6dbf9f2d454ef2dd7a027b9886556627f2a99570b2f6325ec4fa9727e9dd9508"], ["research/artifacts/ed_v1165_dec17/comparison.json", "43d87e58b2ebfafc3131396f3daf24997f2a2044d27b5c020c35682e987684af"], ["research/artifacts/ed_v1166_dec17/reader.npz", "240af955773d39f9c21d8aa19d48631f9f2b012ac5437232f421e0f095c17449"], ["research/artifacts/ed_v900_dec17/keys.json", "92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"], ["research/artifacts/ed_v1171_dec17/fresh_plain.npz", "a40de83ed207d0237e08ccd657abec2b877f8a6b80dc45f2da78ea80b3368aab"], ["research/artifacts/ed_v1171_dec17/fresh_plain_payload.npz", "6b8a8cc2daafdb9b7094877412f6b58e01fb13d2c4c1495b3f6b4304318cdcd4"], ["research/artifacts/ed_v1171_dec17/fresh_plain_adjunct.npz", "375c38e1c3a8440a755b2d9cbee33bb507092046121b581e69d9998e17fd5d4a"], ["research/artifacts/ed_v1171_dec17/fresh_plain_adjunct_payload.npz", "85fabceb928732b50941f0bc374f1a820e9ff1b8055aa31dfdf8342d917688aa"], ["research/artifacts/ed_v1171_dec17/fresh_split.npz", "221c7d6cc42e114bb2ce8bd35cf83c76de47a747c2f6ed11cdc81e63a99623f9"], ["research/artifacts/ed_v1171_dec17/fresh_split_payload.npz", "b2c4942e0ec324a76b22040e239b40ba9fdc81c5554d7287b461b43e3a94336f"], ["research/artifacts/ed_v1171_dec17/fresh_split_adjunct.npz", "27e3ec67924e784cd31cafb5d1269c697d5576b6f10b994f6a60f70046951799"], ["research/artifacts/ed_v1171_dec17/fresh_split_adjunct_payload.npz", "8de61998eaac337a2514503084cbf5ac904aaf0858d0e4b71af1bbc9272203d9"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=24,solve_cap=0,updates=0,deadline_seconds=120,task="Frozen numeric-only readout on second synthetic stress test. Eight lexical heads and sixteen order decodes.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
