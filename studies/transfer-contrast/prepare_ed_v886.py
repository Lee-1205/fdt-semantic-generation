"""Seal once, only after reviewed preflight. Labels only in offline split audit."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v886_dec16'
O=P/'runs/ed_v886_dec16'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'runs/ed_v784_dec16/full_0392'
    control={'784':'e733a9cf024da597cd36091734b2dde471a33c3d2c30ba35209b6417f2a09b53'}
    assert sha(d/'control.pt')==control['784']
    readout=str(d/'layer_00.pt')
    reader=str(P/'runs/ed_v883_dec16/paired_252.pt')
    select=str(P/'research/artifacts/ed_v881_dec16/select.json')
    files={readout:'1d373c13e900b532de7518c1263b9922cbef3ba999d4fd2036294c64db9a352b',
           reader:'3bd6123f2f99a18a533fd70091f0c99b56420bec3665e2fb2ce452d5ed8f4bf4',
           select:'20e523dd81b14e2f28c95f521647968be2017509996cdc90bb4394eff8d2c2eb'}
    for name in ['model_ed_v883.py','model_ed_v821.py']:files[str(P/'scripts'/name)]=sha(P/'scripts'/name)
    for f in ['owned_pre_ed_v788.py','prepare_ed_v886.py','supervise_ed_v886_gpu.py','run_ed_v886_gpu.py','launch_ed_v886.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','compact_ed_v747.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    sources=[str(P/('runs/ed_v%d_dec16/features.npz'%v))for v in (882,872)]
    files[sources[0]]='6735d7ee244f58a1223f82a924dd7e7cd24c16288cc1e659f05e239bc53f64ec'
    files[sources[1]]='cf156d3cee57104d32bcdc33a4aebaf9802b2225cc32a154d69e3166e0766d94'
    return dict(read_only=True,control=control,root=str(P),output=str(O),sources=sources,schema='ed_v886_raw',
        readout=readout,reader=reader,select=select,policy='3 terms after initial .70 residual, rotate by 1 control, M smoothing, no input IDs. Same-token and other-token exchanges on 64 registered sites. No training. Compare full token counts, paired meanings and new errors.',
        device='cuda',authorized=False,files=files,memory=LIMITS,seed=1623,train_rows=0,gum=405,contrasts=64,epochs=0,total_exposure=0,batch=0,
        max_attempts=0,rows=5293,max_calls=8596,upper_calls=8596,anchors=[1024,8],token_cap=512,keep=[],cpu_cache=16,
        solve_cap=0,exact=False,usage=False,gold_condition=False,spell=False,preflight_max_calls=180,wall_seconds=900,max_output_bytes=220*2**20,disk_floor_GiB=102,start_GiB=110,minimum_vram=12*2**30)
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
