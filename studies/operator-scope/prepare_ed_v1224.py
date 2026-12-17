from pathlib import Path
import sys,time,shutil,hashlib,json
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
w=Watch();w.check(True)
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1224_dec17'
worker=P/'scripts/check_ed_v1224.py'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(2**20),b''):w.check();h.update(b)
    return h.hexdigest()
assert __debug__ and not root.exists() and shutil.disk_usage('.').free>110*2**30
files={str(p):sha(p)for p in [worker]+[P/k for k in ["scripts/owned_pre_ed_v788.py","scripts/ed_memory_v576.py","scripts/ed_memory_v512.py","scripts/learning_io_v2.py","scripts/supervise_querycount_partial9_20261027_v3.py","scripts/read_ed_v1147.py","scripts/project_ed_v1136.py","scripts/realize_ed_v1137.py","scripts/order_ed_v1155.py","scripts/packet_ed_v1150.py","scripts/lex_ed_v1164.py","scripts/components_ed_v1096.py","scripts/spelling_ed_v1120.py","scripts/noun_ed_v1176.py","scripts/scope_ed_v1189.py","scripts/canonical_ed_v1193.py","scripts/operators_ed_v1220.py","scripts/lexeme_ed_v1224.py","research/artifacts/ed_v900_dec17/keys.json","research/artifacts/ed_v1094_dec17/grammar.json","research/artifacts/ed_v1096_dec17/model.npz","research/artifacts/ed_v1096_dec17/roots.json","research/artifacts/ed_v1114_dec17/vocab.json","research/artifacts/ed_v1119_dec17/spell.json","research/artifacts/ed_v1140_dec17/decoder.npz","research/artifacts/ed_v1150_dec17/layout.npz","research/artifacts/ed_v1155_dec17/learned.npz","research/artifacts/ed_v1163_dec17/projection.npz","research/artifacts/ed_v1165_dec17/maps.npz","research/artifacts/ed_v1165_dec17/comparison.json","research/artifacts/ed_v1166_dec17/reader.npz","research/artifacts/ed_v1174_dec17/inflections.json","research/artifacts/ed_v1174_dec17/cues.npz","research/artifacts/ed_v1219_dec17/cross_trusted_packet.npz","research/artifacts/ed_v1219_dec17/fresh_trusted_packet.npz","research/artifacts/ed_v1219_dec17/dev_trusted_packet.npz","research/artifacts/ed_v1219_dec17/transfer_trusted_packet.npz","research/artifacts/ed_v1219_dec17/new_trusted_packet.npz","research/artifacts/ed_v1219_dec17/names_trusted_packet.npz","research/artifacts/ed_v1219_dec17/challenge_trusted_packet.npz","research/artifacts/ed_v1219_dec17/temporal_trusted_packet.npz","research/artifacts/ed_v1219_dec17/scope_trusted_packet.npz","research/artifacts/ed_v1220_dec17/cross_relation.json","research/artifacts/ed_v1220_dec17/cross_exchange.json","research/artifacts/ed_v1220_dec17/fresh_relation.json","research/artifacts/ed_v1220_dec17/fresh_exchange.json","research/artifacts/ed_v1220_dec17/dev_relation.json","research/artifacts/ed_v1220_dec17/dev_exchange.json","research/artifacts/ed_v1220_dec17/transfer_relation.json","research/artifacts/ed_v1220_dec17/transfer_exchange.json","research/artifacts/ed_v1220_dec17/new_relation.json","research/artifacts/ed_v1220_dec17/new_exchange.json","research/artifacts/ed_v1220_dec17/names_relation.json","research/artifacts/ed_v1220_dec17/names_exchange.json","research/artifacts/ed_v1220_dec17/temporal_relation.json","research/artifacts/ed_v1220_dec17/temporal_exchange.json","research/artifacts/ed_v1220_dec17/scope_relation.json","research/artifacts/ed_v1220_dec17/scope_exchange.json","research/artifacts/ed_v1222_dec17/map.npz","research/artifacts/ed_v1223_dec17/challenge_trusted_packet.npz","research/artifacts/ed_v1223_dec17/report.json"]]}
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=48,solve_cap=0,updates=0,deadline_seconds=120,task="V1224. Compare plural tag changes and lexical readout. Reuse V1220 output only for byte-identical input packets.")
w.check(True)
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'],t.get('actual',{}).get('identity_verified',False))
assert t['actual']['identity_verified'] and t['exit']['all_owned_processes_gone']
