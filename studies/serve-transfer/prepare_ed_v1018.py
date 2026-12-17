import sys,hashlib,json,shutil,time
from pathlib import Path
from ed_memory_v576 import Watch
from owned_pre_ed_v788 import preflight
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
P=Path('.').resolve()
root=P/'research/artifacts/ed_v1018_dec17'
worker=P/'scripts/check_ed_v1018.py'
w=Watch();w.check(True)
assert worker.is_file()
assert not root.exists()and shutil.disk_usage('.').free>110*2**30
files={str(f):sha(f)for f in [worker,P/'scripts/owned_pre_ed_v788.py',P/'scripts/ed_memory_v576.py',P/'scripts/ed_memory_v512.py',P/'scripts/grammar_ed_v966.py',P/'scripts/contexts_ed_v998.py',P/'scripts/field_ed_v1005.py',P/'scripts/carrier_ed_v1008.py',P/'scripts/report_inputs_ed_v1018.py']}
for path,d in [["research/artifacts/ed_v900_dec17/keys.json","92896650ed12646f8906b5e7febc3e7d8e3df868003f01d87c701c249eebc1ad"],["research/artifacts/ed_v998_dec17/memory2489.npz","9acdf4010737f39e1ce2785a96c69d30c943dc444c3a3feecec4d71dcdbcbd45"],["research/artifacts/ed_v942_dec17/definition.npz","a2c928a0798a4d36856cb001efff21e0d1fc7c465ac9df3355a4800e1b914cc8"],["research/artifacts/ed_v1005_dec17/domain.npz","f6a112d902f79cdf752d9c4a050cef0410e45b679dbf81cc27a9949fe13c691c"],["research/artifacts/ed_v1008_dec17/basis.npz","9e48fdd626bd6ac823c640592a951a84d1fd9f0b3a3f2f6fdd7cc5cfa0354069"],["research/artifacts/ed_v1017_dec17/narrow_text.json","8bd3a91bf6892ec02452e4b6fd67377e2cdfdad5aa1454b02c9ac30ca2668da4"],["research/artifacts/ed_v1017_dec17/broad_text.json","f1d958614b09336bbc56d6310537e00fa6fa5b50435794bbdb048ca342fb9ef0"],["research/artifacts/ed_v1017_dec17/seen_text.json","4117ccaf98304f8effee45010055c0e6f29756875522de631e734deade54242f"],["research/artifacts/ed_v1017_dec17/names_text.json","bf9e0f594f197622b3757f6ca38ed825096a85d05fd9f6e0d93f4dd2bee274dc"],["research/artifacts/ed_v1017_dec17/clues_text.json","56cf9fa2715e8a80868baffe6da14a8c4ea8c3d85139be3f0a19a9cde693c9c4"],["research/artifacts/ed_v1017_dec17/syntax_text.json","78bdf00866c7a89743e0612016dbf51e8b568b87140e8e7a828213307d5a70bf"],["research/artifacts/ed_v1017_dec17/both_text.json","b00d5ba77f8ac4569730d5c7126fafb9f7a08a26c8f9ef988a03c8c2a76a708e"],["research/artifacts/ed_v1017_dec17/swap_text.json","18cc40fd9fbff7ceedf6a5ccaaa8bd8c52787fd65f7a60cd8d172d8ce274cf62"],["research/artifacts/ed_v1017_dec17/neg_text.json","9b5ded0da8a262bc9fe7fa96e7766fbd9d9e4bff429869d58482067dfc18ce27"],["research/artifacts/ed_v1017_dec17/count_text.json","9d5c28e84999dde09f0e3a246ceb7e7c11f6a75fd8b43e5cce418fd674f634fc"],["research/artifacts/ed_v1017_dec17/day_text.json","f8c3f4b3cf386a97175d59ea8817357fd99774c1be68967513dded0e5216b89b"],["research/artifacts/ed_v1017_dec17/passive_text.json","b3cffc21488e3b80efdc6ae2d57c9491fa9c79327e36397deeea91b24a636cb3"],["research/artifacts/ed_v1017_dec17/sense_text.json","3dc63b3766346eb0e3b1917de120505316570b734c2f699a0e7ec8f8a48ddde1"]]:
    assert sha(P/path)==d
    files[str(P/path)]=d
a=dict(root=str(P),output=str(root),authorized=False,files=files,max_calls=0,solve_cap=0,updates=0,deadline_seconds=120,task="Source-only lexical vectors and soft induced group and domain contextual membership, 22016 inputs once plus reversed batch check, no gold.")
root.mkdir()
with (root/'proposal.json').open('x')as f:json.dump(a,f,indent=1)
t=preflight(root/'proposal.json',root,worker,120)
print(t['status'],t['report'],t['exit'])