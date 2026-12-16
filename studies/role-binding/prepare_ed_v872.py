"""Seal once, only after reviewed preflight. Labels only in offline split audit."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v872_dec16'
O=P/'runs/ed_v872_dec16'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    control={};files={}
    for v,digest in [('784','876369b0384de3570b73c7183dee1826bc71e00a6dadf43407e6c7f464edd0bd')]:
        folder=P/'runs'/('ed_v'+v+'_dec16')
        path=folder/'full_0392'
        assert sha(path/'complete.json')==digest
        m=read(path/'complete.json');control[v]=m['sha']
        assert read(folder/'result.json')['final']==m['sha'] and sha(path/'control.pt')==m['sha']
        for filename,size,pin,alg in m['files']:
            f=path/filename
            assert f.stat().st_size==size
            files[str(f)]=pin
        for f in (folder/'result.json',path/'control.pt',path/'complete.json'):files[str(f)]=sha(f)
    for f in ['owned_pre_ed_v788.py','prepare_ed_v872.py','supervise_ed_v872_gpu.py','run_ed_v872_gpu.py','launch_ed_v872.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','compact_ed_v747.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    a=P/'research/artifacts/ed_v871_dec16'
    b=P/'research/artifacts/ed_v870_dec16'
    sources=[str(z)for z in [a/'train.json',a/'held.json',b/'inputs.json']]
    files.update(dict(zip(sources,['4600e771214879ff7d2266dc23f9f4ad022e9fd3166874c85ec717eb9506c71f','6a603ea69d0ae01958b28b9c35e2e0f3a170276a7d28978f3f54721210651acf','db0f31304fb944a0e8ee57346b74c39082cf8be65ddab8c5b30bed7f429b842e'])))
    return dict(read_only=True,control=control,root=str(P),output=str(O),sources=sources,schema='ed_v872_raw',
        device='cuda',authorized=False,files=files,memory=LIMITS,seed=1623,train_rows=0,gum=0,contrasts=0,epochs=0,total_exposure=0,batch=0,
        max_attempts=0,rows=1952,max_calls=1714,upper_calls=1714,anchors=[1024,8],token_cap=512,keep=[],cpu_cache=16,
        solve_cap=0,exact=False,usage=False,gold_condition=False,spell=False,preflight_max_calls=180,wall_seconds=900,max_output_bytes=520*2**20,disk_floor_GiB=102,start_GiB=110,minimum_vram=12*2**30)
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
    review=dict(proposal=sha(q),status=sha(f))
    if sys.argv[1:]==['check']:write(c,review);print(review);return
    assert sys.argv[1:]==['seal'] and read(c)==review
    w.check(True);t=int(time.time());p.update(start=t,cutoff=t+780,deadline=t+900,authorized=True,checked=sha(c),**review)
    O.mkdir(exist_ok=False);write(O/'plan.json',p);print(sha(O/'plan.json'))
if __name__=='__main__':main()
