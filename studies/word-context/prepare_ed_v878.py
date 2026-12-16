"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v878_dec16'
O=P/'runs/ed_v878_dec16'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'runs/ed_v818_dec16'
    assert read(d/'final_status.json')['exit']['all_owned_processes_gone'] and read(d/'result.json')['updates']==0
    parent=P/'runs/ed_v877_dec16'
    assert read(parent/'final_status.json')['exit']['all_owned_processes_gone'] and sha(parent/'result.json')=='b1bdc71bb35dfa0434c88ae256bf711d8ef5349f2e95c5f4fb9f44d3e8147b2d'
    control={'784':'e733a9cf024da597cd36091734b2dde471a33c3d2c30ba35209b6417f2a09b53'}
    assert read(d/'plan.json')['control']==control
    files={str(d/'features.npz'):'c91e2deeebf70bccc529f0294a553464c2cc1e67218290ef9a54ea1145a777ee'}
    assert sha(d/'result.json')=='e01b5b3f45e2adcdbcfead2539d324582bf83d71e6b00519db67c935991c40ac'
    assert sha(d/'plan.json')==read(d/'result.json')['plan_SHA'] and read(d/'result.json')['exports']['features.npz']==files[str(d/'features.npz')]
    for f in ['model_ed_v821.py','model_ed_v878.py','owned_pre_ed_v788.py','prepare_ed_v878.py','supervise_ed_v878_gpu.py','run_ed_v878_gpu.py','launch_ed_v878.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','compact_ed_v747.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    a=P/'research/artifacts/ed_v817_dec16'
    files[str(a/'inputs.json')]='1f4b4f2ddc1768b3758592e6c0fb5387277f2079814fe69b092da6a90bfd8010'
    files[str(a/'train.json')]='c2a7a230f11250a19412445172272a0c9689e43b07eb1cbeb59f4541897a24e2'
    files[str(a/'select.json')]='6d6421f9ea2127ad522f26cf86d4b069a2ec3b4d68e4c922bd5fb3efdfb67793'
    base=P/'runs/ed_v784_dec16/full_0392/layer_00.pt'
    files[str(base)]='1d373c13e900b532de7518c1263b9922cbef3ba999d4fd2036294c64db9a352b'
    return dict(read_only=False,base=str(base),features=str(d/'features.npz'),train=str(a/'train.json'),select=str(a/'select.json'),variants=['diffuse','uniform','diffuse_aux','uniform_aux'],contract='memory_read_v1',task='EWT word supersenses',loss='CE final .65 prior .15 query .10 neighbors .10',
        policy='lexical frequency c/(c+3); Kp top8, Kc 1024 soft writes scaled by 1024 vs uniform, diagonal 0, fixed distance, sum +1; aux adds .25 CE Kc on non-singletons',
        analysis='Primary diffuse vs V877 frequency, uniform. Factorial auxiliary. Report nonzero memory, effect of Kc removal, all 1118, 129 novel, 46 cold, 47 pairs. Reject connectivity alone as semantic improvement.',optimizer='AdamW cosine .00065 / .006 wd .01 clip 1 fp32',control=control,root=str(P),output=str(O),input=str(a/'inputs.json'),schema='ed_v878_raw',
        device='cuda',authorized=False,files=files,memory=LIMITS,seed=1623,train_rows=2436,gum=0,contrasts=0,epochs=10,total_exposure=97440,batch=48,
        max_attempts=2040,rows=3738,max_calls=2264,upper_calls=2264,anchors=[1024,8],token_cap=5040,keep=[255,510],cpu_cache=16,
        solve_cap=0,exact=False,usage=False,gold_condition=False,spell=False,preflight_max_calls=180,wall_seconds=900,max_output_bytes=300*2**20,disk_floor_GiB=102,start_GiB=110,minimum_vram=12*2**30)
def main():
    assert __debug__ and not O.exists()and shutil.disk_usage(P).free>=110*2**30
    w=Watch();w.check(True)
    q=A/'proposal.json';c=A/'checked.json'
    p=plan()
    if sys.argv[1:]==['prepare']:
        A.mkdir(exist_ok=False);write(q,p);print(sha(q));return
    assert read(q)==p
    f=A/'cpu_preflight_owned/final_status.json';s=read(f)
    assert s['status']=='CPU_PREFLIGHT_PASS'and s['exit']['all_owned_processes_gone'] and s['actual']['identity_verified'] and s['worker_exit_code']==0
    r=s['report'];assert r['plan_SHA']==sha(q)and r['read_only'] and r['frozen'] and r['full_shapes']and r['repeat']and not r['CUDA_initialized']
    assert r['temporary_steps']==12 and r['calls']['probe']==24
    review=dict(proposal=sha(q),status=sha(f))
    if sys.argv[1:]==['check']:write(c,review);print(review);return
    assert sys.argv[1:]==['seal'] and read(c)==review
    w.check(True);t=int(time.time());p.update(start=t,cutoff=t+780,deadline=t+900,authorized=True,checked=sha(c),**review)
    O.mkdir(exist_ok=False);write(O/'plan.json',p);print(sha(O/'plan.json'))
if __name__=='__main__':main()
