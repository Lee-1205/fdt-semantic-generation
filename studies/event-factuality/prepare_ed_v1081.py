import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1081_dec17'
worker=P/'scripts/check_ed_v1081.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/grammar_ed_v966.py',P/'scripts/contexts_ed_v998.py',P/'scripts/field_ed_v1005.py',P/'scripts/carrier_ed_v1008.py',P/'scripts/scope_inputs_ed_v1034.py',P/'scripts/data_ed_v779.py',P/'scripts/model_ed_v1060.py',P/'scripts/typed_ed_v1049.py',P/'scripts/stream_ed_v1039.py',P/'scripts/bind_ed_v1081.py']}
for path,d in [["research/artifacts/ed_v778_dec16/fb374d419588a4632f3f557e76b4b70aebbca790","446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"],["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v1005_dec17/domain.npz","f6a112d902f79cdf752d9c4a050cef0410e45b679dbf81cc27a9949fe13c691c"],["research/artifacts/ed_v1008_dec17/basis.npz","9e48fdd626bd6ac823c640592a951a84d1fd9f0b3a3f2f6fdd7cc5cfa0354069"],["research/artifacts/ed_v1034_dec17/bpe.npy","8e9a7c401740955494913347546bc9a92e7b2f417b2440099e519526ba317e6d"],["research/artifacts/ed_v1033_dec17/sign.npz","7583251a58eeebe9074915dfdb6a964fb9b9c23831e6b9d2c85c058cb521fb9d"],["research/artifacts/ed_v1043_dec17/centers.npz","c19f0a00aa3a923ae0521494a8b0162df462d25b03cb9942a247cb79852b8e06"],["research/artifacts/ed_v1063_dec17/evidence.npz","ac50b1f5abb2efa5a7f738fb6501759bc334117b72c5bde87c9f18439f6d09fb"],["runs/ed_v1060_dec17/full_768.pt","1beadd6c806ced1d3789306778ac3246c6dc86632b66b6dd46af5f62d5878c10"],["research/artifacts/ed_v1067_dec17/prior.npz","d57ae29670d4e142a2f9b41d61bff2f65369dc9c3c26d671939187c03fa1b214"],["research/artifacts/ed_v1074_dec17/input.json","791e0752e4a8f222c9acf7181e5b833be0452c80fed1fef6c0c70887e4d43734"],["research/artifacts/ed_v1077_dec17/alias.npy","2843bba02eed1a8088b74478ee8f35c8ba4eda5bcd81bf020fd3a29c5fc59786"],["research/artifacts/ed_v1078_dec17/input.json","41bd39c1b8e109b28b6e206ec9d7727e650e7476d1ad6dc9f0df3c43afc8f903"],["research/artifacts/ed_v1064_dec17/input.json","9663800e2315b0df259aa105697a637ad098ea48443b760b54f631b164964404"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=128,solve_cap=0,updates=0,deadline_seconds=120,task="Two alphabetic actor positions only for the English proper-name transfer study. Earlier scope and new mixed length.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])