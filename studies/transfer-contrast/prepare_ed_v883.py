"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v883_dec16'
O=P/'runs/ed_v883_dec16'
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def read(x):return json.loads(Path(x).read_bytes())
def write(x,d):
    with x.open('x')as f:json.dump(d,f,sort_keys=True,indent=1)
def plan():
    d=P/'runs/ed_v882_dec16'
    assert read(d/'final_status.json')['exit']['all_owned_processes_gone']and not read(d/'root_terminal_native.json')['remaining']
    control=read(d/'plan.json')['control']
    assert sha(d/'result.json')=='b6e25e6742e7e0fb53bcd51c2040cbd867a56a43c4d53615a474c9e12f17dfa7'
    assert sha(d/'plan.json')==read(d/'result.json')['plan_SHA']
    files={str(d/'features.npz'):'6735d7ee244f58a1223f82a924dd7e7cd24c16288cc1e659f05e239bc53f64ec'}
    for f in ['model_ed_v821.py','model_ed_v883.py','owned_pre_ed_v788.py','prepare_ed_v883.py','supervise_ed_v883_gpu.py','run_ed_v883_gpu.py','launch_ed_v883.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','compact_ed_v747.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    a=P/'research/artifacts/ed_v881_dec16'
    files[str(a/'supervision.json')]='60656dc4d87dc9b8639b960691465a9f66d125232d59758d0192378b3613708f'
    files[str(a/'order.json')]='24a346cfd7d4638fae63eec78391469547425d731099f575ba5a39ddb6b5ed2f'
    files[str(a/'select.json')]='20e523dd81b14e2f28c95f521647968be2017509996cdc90bb4394eff8d2c2eb'
    return dict(read_only=False,order=str(a/'order.json'),features=str(d/'features.npz'),train=str(a/'supervision.json'),select=str(a/'select.json'),variants=['basic','paired','uniform_basic','uniform_paired'],contract='packet_contrast_v1',task='EWT word supersenses, GUM cross-document geometry only',loss='CE final .65 prior .15 query .10 neighbors .10, paired adds .35 rank same POS + same lemma across docs + .5 same doc',
        policy='V784 dual-memory packet only, no table or token IDs. Kp top8, Kc self excluded dense vs uniform. Equal order all arms.',
        analysis='Select step separately per arm using only 63 inner docs: maximize mean of overall accuracy, novel noun accuracy, same form joint and cross-lemma AUC. Earlier wins ties. Primary paired vs basic; matched uniform controls. Report dev unseen, GUM native type AUC, frequency backoff, 16 new near/far contrasts. No scaling unless consistent gains on new words, contrasts, geometry and no overall loss vs backoff.',optimizer='AdamW cosine .00065 / .006 wd .01 clip 1 fp32',control=control,root=str(P),output=str(O),schema='ed_v883_raw',
        device='cuda',authorized=False,files=files,memory=LIMITS,seed=1623,train_rows=2006,gum=405,contrasts=64,epochs=6,total_exposure=48144,batch=48,
        max_attempts=1008,rows=3341,max_calls=1344,upper_calls=1344,anchors=[1024,8],token_cap=5040,keep=[84,168,252],cpu_cache=16,
        solve_cap=0,exact=False,usage=False,gold_condition=False,spell=False,preflight_max_calls=180,wall_seconds=900,max_output_bytes=360*2**20,disk_floor_GiB=102,start_GiB=110,minimum_vram=12*2**30)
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
