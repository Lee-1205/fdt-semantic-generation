"""Seal once, only after reviewed preflight. Training labels supervise train-only loss."""
from pathlib import Path
import sys,time,json,hashlib,shutil,ast
from ed_memory_v576 import Watch,LIMITS
P=Path(__file__).resolve().parents[1]
A=P/'research/artifacts/ed_v890_dec16'
O=P/'runs/ed_v890_dec16'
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
    for f in ['model_ed_v821.py','model_ed_v890.py','owned_pre_ed_v788.py','prepare_ed_v890.py','supervise_ed_v890_gpu.py','run_ed_v890_gpu.py','launch_ed_v890.ps1','model_ed_v780.py','model_ed_v784.py','event_ed_v748.py','compact_ed_v747.py','shard_ed_v747.py','ed_memory_v576.py','ed_memory_v512.py','supervise_querycount_partial9_20261027_v3.py','learning_io_v2.py','owned_output_size_v52.py']:
        file=P/'scripts'/f
        files[str(file)]=sha(file)
    a=P/'research/artifacts/ed_v881_dec16'
    files[str(a/'supervision.json')]='60656dc4d87dc9b8639b960691465a9f66d125232d59758d0192378b3613708f'
    alt=P/'runs/ed_v889_dec16'
    b=P/'research/artifacts/ed_v890_data_dec16'
    assert read(alt/'final_status.json')['exit']['all_owned_processes_gone']and not read(alt/'root_terminal_native.json')['remaining']
    assert sha(alt/'result.json')=='1292b0f60f4836426204a3a2b13d323ebf512c3516fd8ad7302d47ecf5efdd1a'
    assert read(alt/'result.json')['weights']==read(d/'result.json')['weights']
    assert sha(alt/'plan.json')==read(alt/'result.json')['plan_SHA']
    readout=P/'runs/ed_v784_dec16/full_0392/layer_00.pt'
    files[str(readout)]='1d373c13e900b532de7518c1263b9922cbef3ba999d4fd2036294c64db9a352b'
    files[str(b/'order.json')]='8da6800d8525c0deb0f5bbc6f44bd76bb2be3123868125869399e6056384eff3'
    files[str(b/'labels.json')]='4bb0cf732a4e625853fe9df656b04135db80863921cf90168a4289cbf806fa37'
    files[str(alt/'features.npz')]='845c90de722d58e64503c17c064ea903643e9c53ce4dbcbe8dec9166ea185031'
    files[str(a/'select.json')]='20e523dd81b14e2f28c95f521647968be2017509996cdc90bb4394eff8d2c2eb'
    return dict(read_only=False,order=str(b/'order.json'),other_count=1896,attributes=str(b/'labels.json'),readout=str(readout),second=str(alt/'features.npz'),features=str(d/'features.npz'),train=str(a/'supervision.json'),select=str(a/'select.json'),variants=['factor','uniform'],contract='factor_binding_v1',task='Test lexical fields plus two crossed attributes. Keep V784 frozen; edit via learned 2-D meaning only.',
        policy='No source or targets to predictor. Two sentence-local fuzzy paths. Training-only binding annotations and full-vocabulary verbalization. Uniform read control, neutral, inverted, paired intervention. No category labels at inference.',
        loss='web .55 CE sum +.20 CE prior +.25 CE neighbor, authored 1.5 roles+.6 attr+.5 meaning+.18 language',
        analysis='Fixed terminal. All web dev, novel, pairs, unseen AUC vs counts and uniform. All 1032 held forms independently score untouched, semantics, distance, dual, unseen words and cross swaps. Do not scale on template gains alone.',
        optimizer='AdamW cosine .0012 / .009 wd .01 clip 1 fp32',control=control,root=str(P),output=str(O),schema='ed_v890_raw',
        device='cuda',authorized=False,files=files,memory=LIMITS,seed=1623,train_rows=2006,gum=405,contrasts=64,epochs=6,total_exposure=34440,batch=48,
        max_attempts=504,rows=3341,max_calls=3066,upper_calls=3066,anchors=[1024,8],token_cap=7300,keep=[126,252],cpu_cache=16,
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
    assert r['temporary_steps']==6 and r['calls']['probe']==24
    review=dict(proposal=sha(q),status=sha(f))
    if sys.argv[1:]==['check']:write(c,review);print(review);return
    assert sys.argv[1:]==['seal'] and read(c)==review
    w.check(True);t=int(time.time());p.update(start=t,cutoff=t+780,deadline=t+900,authorized=True,checked=sha(c),**review)
    O.mkdir(exist_ok=False);write(O/'plan.json',p);print(sha(O/'plan.json'))
if __name__=='__main__':main()
