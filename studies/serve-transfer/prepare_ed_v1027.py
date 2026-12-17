import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1027_dec17'
worker=P/'scripts/check_ed_v1027.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/grammar_ed_v966.py',P/'scripts/contexts_ed_v998.py',P/'scripts/field_ed_v1005.py',P/'scripts/carrier_ed_v1008.py',P/'scripts/report_inputs_ed_v1018.py',P/'scripts/contrast_ed_v1022.py',P/'scripts/model_ed_v1024.py',P/'scripts/local_polarity_ed_v1026.py']}
for path,d in [["research/artifacts/ed_v1026_dec17/local.npz","ec2c61b3f5f84e0eb8e267afdb6ac37e9f6a6b9737a300ac7f7acde9c0002b1c"],["research/artifacts/ed_v1017_dec17/clues_text.json","56cf9fa2715e8a80868baffe6da14a8c4ea8c3d85139be3f0a19a9cde693c9c4"],["research/artifacts/ed_v1017_dec17/table.npz","69d76730c6909a578e6acfdca114e49f1f0e9eeebf3cabec283e5e7e77bf301e"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v1005_dec17/domain.npz","f6a112d902f79cdf752d9c4a050cef0410e45b679dbf81cc27a9949fe13c691c"],["research/artifacts/ed_v1008_dec17/basis.npz","9e48fdd626bd6ac823c640592a951a84d1fd9f0b3a3f2f6fdd7cc5cfa0354069"],["runs/ed_v1024_dec17/broad_768.pt","26500dbaec29775f559caf117b1cb1a09d5065d92ecc066949affd204debab1c"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=144,solve_cap=0,updates=0,deadline_seconds=120,task="Crossed 17 verb forms plus 7 new stresses. Fixed E and D, compare original vs localized polarity. All scoring separate.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])