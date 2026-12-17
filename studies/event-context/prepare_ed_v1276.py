from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1276_dec17'
worker=P/'scripts/check_ed_v1276.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>108*2**30+20*2**20
files={str(p):sha(p)for p in [worker,Path(__file__).resolve()]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/read_ed_v1147.py","scripts/project_ed_v1136.py","scripts/realize_ed_v1137.py","scripts/order_ed_v1155.py","scripts/packet_ed_v1150.py","scripts/lex_ed_v1164.py","scripts/components_ed_v1096.py","scripts/spelling_ed_v1120.py","scripts/noun_ed_v1176.py","scripts/scope_ed_v1189.py","scripts/canonical_ed_v1193.py","scripts/operators_ed_v1220.py","scripts/lexeme_ed_v1224.py","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1114_dec17/vocab.json","research/artifacts/ed_v1119_dec17/spell.json","research/artifacts/ed_v1140_dec17/decoder.npz","research/artifacts/ed_v1150_dec17/layout.npz","research/artifacts/ed_v1155_dec17/learned.npz","research/artifacts/ed_v1163_dec17/projection.npz","research/artifacts/ed_v1165_dec17/maps.npz","research/artifacts/ed_v1165_dec17/comparison.json","research/artifacts/ed_v1166_dec17/reader.npz","research/artifacts/ed_v1174_dec17/inflections.json","research/artifacts/ed_v1174_dec17/cues.npz","research/artifacts/ed_v1222_dec17/map.npz","scripts/change_ed_v1263.py","scripts/edges_ed_v1254.py","scripts/metric_ed_v1231.py","scripts/product_ed_v1232.py","scripts/share_ed_v1240.py","scripts/compare_ed_v1242.py","scripts/contrast_ed_v1245.py","research/artifacts/ed_v1231_dec17/basis.npz","research/artifacts/ed_v1232_dec17/matrix.npz","research/artifacts/ed_v1242_dec17/read.npz","research/artifacts/ed_v1248_dec17/model.npz","research/artifacts/ed_v1254_dec17/edges.npz","research/artifacts/ed_v1262_dec17/change.npz","scripts/phrase_ed_v1268.py","research/artifacts/ed_v1275_dec17/names_trusted_packet.npz","research/artifacts/ed_v1275_dec17/names_trusted_scene.npz","research/artifacts/ed_v1275_dec17/verbs_trusted_packet.npz","research/artifacts/ed_v1275_dec17/verbs_trusted_scene.npz","research/artifacts/ed_v1275_dec17/joint_trusted_packet.npz","research/artifacts/ed_v1275_dec17/joint_trusted_scene.npz","research/artifacts/ed_v1275_dec17/dev_trusted_packet.npz","research/artifacts/ed_v1275_dec17/dev_trusted_scene.npz","research/artifacts/ed_v1275_dec17/transfer_trusted_packet.npz","research/artifacts/ed_v1275_dec17/transfer_trusted_scene.npz"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=40,solve_cap=0,output_mib=20,updates=0,deadline_seconds=120,task="V1276. Frozen decoder factorial. Anonymous role exchange, modifier transfer, no labels.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
