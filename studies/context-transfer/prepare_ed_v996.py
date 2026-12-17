"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v996_dec17'
O=P/'runs/ed_v996_dec17'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'research/artifacts/ed_v995_dec17'
    r=read(d/'cpu_preflight_owned/final_status.json')
    assert r['status']=='CPU_PREFLIGHT_PASS'and r['exit']['all_owned_processes_gone']
    files={}
    for f in ['model_ed_v996.py','owned_pre_ed_v788.py','prepare_ed_v996.py','supervise_ed_v996_gpu.py','run_ed_v996_gpu.py','launch_ed_v996.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','text_generation_support_v1.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    order=d/'order.npz'
    files[str(d/'train.npz')]='ef83942795e01aafca1925f11cbada65ccc7dc05cd5ccbf639b3264057c73f33'
    files[str(order)]='d400ad6225f40c1e50e17c63fa934788c367926a388ba5292f269a244a135571'
    return dict(read_only=False,order=str(order),features=str(d/'train.npz'),variants=['context'],contract='neighbor_only',
        task='Learn English contextual usage on V995 training positions only. No center or identical spellings visible, no scoring labels.',
        policy='One pass. First 256 and final. No change to Kp/Kc, Exact off. Candidate language side branch only.',
        loss='cross_entropy all 20307 output words',optimizer='AdamW cosine .006 to .0012 wd .01 clip 1 fp32',
        root=str(P),output=str(O),schema='ed_v996_raw',device='cuda',authorized=False,files=files,memory=LIMITS,seed=996,train_rows=10193431,gum=0,contrasts=0,epochs=1,total_exposure=10193431,batch=4096,
        max_attempts=2489,rows=1788208,max_calls=2489,upper_calls=2489,token_cap=10,keep=[256,2489],cpu_cache=16,
        solve_cap=0,exact=False,usage=False,gold_condition=False,spell=False,preflight_max_calls=5,wall_seconds=900,max_output_bytes=480*2**20,disk_floor_GiB=102,start_GiB=110,minimum_vram=12*2**30)
def main():
    assert __debug__ and not O.exists()and shutil.disk_usage(P).free>=110*2**30
    w=Watch();w.check(True)
    q=A/'proposal.json';c=A/'checked.json'
    p=plan()
    if sys.argv[1:]==['prepare']:
        A.mkdir(exist_ok=False)

        write(q,p);print(sha(q));return
    assert read(q)==p
    f=A/'cpu_preflight_owned/final_status.json';s=read(f)
    assert s['status']=='CPU_PREFLIGHT_PASS'and s['exit']['all_owned_processes_gone'] and s['actual']['identity_verified'] and s['worker_exit_code']==0
    r=s['report'];assert r['plan_SHA']==sha(q)and r['read_only'] and r['frozen'] and r['full_shapes']and r['repeat']and not r['CUDA_initialized']
    assert r['temporary_steps']==3 and r['calls']['probe']==5
    review=dict(proposal=sha(q),status=sha(f))
    if sys.argv[1:]==['check']:write(c,review);print(review);return
    assert sys.argv[1:]==['seal'] and read(c)==review
    w.check(True);t=int(time.time());p.update(start=t,cutoff=t+780,deadline=t+900,authorized=True,checked=sha(c),**review)
    O.mkdir(exist_ok=False)

    write(O/'plan.json',p);print(sha(O/'plan.json'))
if __name__=='__main__':main()
