import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1085_dec17'
worker=P/'scripts/check_ed_v1085.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/grammar_ed_v966.py',P/'scripts/contexts_ed_v998.py',P/'scripts/field_ed_v1005.py',P/'scripts/carrier_ed_v1008.py',P/'scripts/scope_inputs_ed_v1034.py',P/'scripts/data_ed_v779.py']}
for path,d in [["research/artifacts/ed_v778_dec16/fb374d419588a4632f3f557e76b4b70aebbca790","446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v1005_dec17/domain.npz","f6a112d902f79cdf752d9c4a050cef0410e45b679dbf81cc27a9949fe13c691c"],["research/artifacts/ed_v1008_dec17/basis.npz","9e48fdd626bd6ac823c640592a951a84d1fd9f0b3a3f2f6fdd7cc5cfa0354069"],["research/artifacts/ed_v1034_dec17/bpe.npy","8e9a7c401740955494913347546bc9a92e7b2f417b2440099e519526ba317e6d"],["research/artifacts/ed_v993_dec17/test_inputs.json","15026d708dd672c67efa269d6d5f04ab452fae9e70794f4c0b923444508a341e"],["research/artifacts/ed_v1073_dec17/sentences.json","d9026b299e7ba917ce39b2ff6870f84a80ce2558bfd83f98ee66589255646d6c"],["research/artifacts/ed_v1084_dec17/co.npz","cb7706ab3ee0c2d3a3b6cce374723b4a430a61806cb867a6fe4c9f50d1a851b6"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=2,solve_cap=0,updates=0,deadline_seconds=120,task="Five conditions. Compare labeled and weak evidence vs permuted classes on frozen sense inventory; no decoder, no test labels.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])