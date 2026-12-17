"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v925b_dec17'
O=P/'runs/ed_v925b_dec17'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'research/artifacts/ed_v924_dec17'
    r=read(d/'cpu_preflight_owned/final_status.json')
    assert r['status']=='CPU_PREFLIGHT_PASS'and r['exit']['all_owned_processes_gone']
    files={}
    for f in ['model_ed_v925.py','owned_pre_ed_v788.py','prepare_ed_v925b.py','supervise_ed_v925b_gpu.py','run_ed_v925b_gpu.py','launch_ed_v925b.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','text_generation_support_v1.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    order=P/'research/artifacts/ed_v923_dec17/schedule.npz'
    files[str(d/'train.npz')]='d03b093f55a466023c73016d853c43d656cb79cedfef09082ce56afe5ebec0c1'
    files[str(d/'held.npz')]='0580b4bfc5aae23a21fde4bbf8197ff5e976a8e0d644a2d3ba913a3ebbf5a76a'
    files[str(order)]='fa84f0c90eeea9d3e99ab7ddc79773aa66a684798f4a07cf938c229354d33dfb'
    return dict(read_only=False,order=str(order),features=str(d/'train.npz'),held=str(d/'held.npz'),variants=['continuous','sets'],contract='fine_contrast',
        task='Fine meaning contrast on 3 disjoint documents per triple. Hold out one fifth of TRAIN lemma hashes as targets plus overlapping spellings.',
        policy='Same initialization, order, 6 epochs. Kp, Kc, topical prior. Only sets arm adds induced memberships. Epoch 1 and 6 fixed. Final sets off, cyclic misalignment, topic off.',
        loss='softplus(-5*cosine_margin), occurrence-independent mapping, no auxiliary terms',
        analysis='Held 66 documents. Fixed V915b trials. Report words and occurrences. Primary metric macro by spelling. Excluded lemmas separately.',
        optimizer='AdamW cosine .0015 to .0003 wd .01 clip 1 fp32',control='V913+914+916 frozen',root=str(P),output=str(O),schema='ed_v925b_raw',
        device='cuda',authorized=False,files=files,memory=LIMITS,seed=925,train_rows=34437,gum=0,contrasts=32660,epochs=6,total_exposure=1175760,batch=256,
        max_attempts=1536,rows=177907,max_calls=2800,upper_calls=2800,anchors=[1567,32],token_cap=768,keep=[128,768],cpu_cache=16,
        solve_cap=0,exact=False,usage=False,gold_condition=False,spell=False,preflight_max_calls=180,wall_seconds=900,max_output_bytes=480*2**20,disk_floor_GiB=102,start_GiB=110,minimum_vram=12*2**30)
def main():
    assert __debug__ and not O.exists()and shutil.disk_usage(P).free>=110*2**30
    w=Watch();w.check(True)
    q=A/'proposal.json';c=A/'checked.json'
    p=plan()
    if sys.argv[1:]==['prepare']:
        A.mkdir(exist_ok=False)
        for f in ('LICENSE','SemCor_README'):shutil.copyfile(P/'research/artifacts/ed_v900_dec17'/f,A/f)
        write(q,p);print(sha(q));return
    assert read(q)==p
    f=A/'cpu_preflight_owned/final_status.json';s=read(f)
    assert s['status']=='CPU_PREFLIGHT_PASS'and s['exit']['all_owned_processes_gone'] and s['actual']['identity_verified'] and s['worker_exit_code']==0
    r=s['report'];assert r['plan_SHA']==sha(q)and r['read_only'] and r['frozen'] and r['full_shapes']and r['repeat']and not r['CUDA_initialized']
    assert r['temporary_steps']==6 and r['calls']['probe']==14
    review=dict(proposal=sha(q),status=sha(f))
    if sys.argv[1:]==['check']:write(c,review);print(review);return
    assert sys.argv[1:]==['seal'] and read(c)==review
    w.check(True);t=int(time.time());p.update(start=t,cutoff=t+780,deadline=t+900,authorized=True,checked=sha(c),**review)
    O.mkdir(exist_ok=False)
    for f in ('LICENSE','SemCor_README'):shutil.copyfile(A/f,O/f)
    write(O/'plan.json',p);print(sha(O/'plan.json'))
if __name__=='__main__':main()
