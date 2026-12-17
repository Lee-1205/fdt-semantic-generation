"""Torch-free, fixed-clock Windows owner for V1146 GPU fuzzy sets only on C."""
from ed_memory_v576 import LIMITS,Watch
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from filelock import FileLock
import learning_io_v2 as io
from owned_output_size_v52 import owned_output_bytes
import supervise_querycount_partial9_20261027_v3 as native

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--validate',action='store_true')
    args=parser.parse_args()
    plan_path=args.plan.resolve()
    p=io.load_json(plan_path)
    watch=Watch();watch.check(True)
    if p['memory']!=LIMITS or p['epochs']!=12 or p['total_exposure']!=246744:raise ValueError('contract mismatch')
    output=Path(p['output'])
    worker=ROOT/'scripts/run_ed_v1146_gpu.py'
    if (p['schema']!='ed_v1146_raw' or p['wall_seconds']!=900 or p['max_calls']!=4320 or p['max_attempts']!=3864 or p['train_rows']!=10281 or p['solve_cap']!=0 or p['max_output_bytes']!=480*1024**2 or p['disk_floor_GiB']!=102 or p['preflight_max_calls']!=14):
        raise ValueError('bounded fuzzy sets')
    for name,digest in p['files'].items():
        if native.sha256(Path(name))!=digest:raise ValueError('input pin')
    assert p['token_cap']==159 and not p['read_only']
    assert p['device']=='cuda' and p['minimum_vram']==12*2**30
    result=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True,creationflags=native._no_window())
    if int(result.stdout.strip())<12288:raise MemoryError('GPU floor')
    if p['gold_condition'] or p['usage'] or p['spell'] or p['gum']!=0 or p['contrasts']!=0:raise ValueError('autonomous only')
    if output.resolve()!=ROOT/'runs/ed_v1146_dec17' or p['upper_calls']!=4320 or p['rows']!=3557:
        raise ValueError('unique output and row count')
    if shutil.disk_usage(ROOT).free<110*1024**3:raise OSError('V1146 C: minimum start reserve')
    inventory=native.run_native(['powershell.exe','-NoProfile','-NonInteractive','-Command',
        "$ErrorActionPreference='Stop'; Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" | Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"],
        check=True,capture_output=True,text=True,timeout=8,creationflags=native._no_window())
    rows=json.loads(inventory.stdout) if inventory.stdout.strip() else []
    if isinstance(rows,dict):
        rows=[rows]
    for row in rows:
        if row['ProcessId'] in {os.getpid(),os.getppid()}:continue
        invoked=native.invoked_script(row.get('CommandLine') or '') or ''
        if (str(ROOT).lower().replace('\\','/') in invoked or Path(invoked).name in (worker.name,Path(__file__).name)) and Path(invoked).name.startswith(('run_','profile_long_','supervise_')):
            raise RuntimeError('another model/profile worker exists')
    if p['cpu_cache']!=16 or p['keep']!=[483,1932] or p['seed']!=1146 or p['batch']!=64 or p['exact']:raise ValueError('schedule')
    assert p['variants']==['roles','tree'] and p['contract']=='tree'
    assert not any(Path(name).name in ('gold.json','scoring.json','inputs.json','labels.json','training.json','status_data_ed_v1058.py') for name in p['files'])
    assert p['conditions']==['normal','noC','noP','rotateC']
    assert 2*12*161==p['max_attempts'] and 2*(12*161+4*(32+22+3))==p['max_calls']
    assert p['total_exposure']==p['train_rows']*24
    assert {str(Path(k).relative_to(ROOT/'research/artifacts')).replace(chr(92),'/') for k in p['files'] if k.endswith('.npz')}=={'ed_v1144_dec17/train.npz','ed_v1144_dec17/order.npz',*['ed_v1145_dec17/'+k+'.npz' for k in ['fit','dev','transfer','swap']]}
    if args.validate:
        assert not p['authorized'] and not output.exists()
        from owned_pre_ed_v788 import preflight
        report=preflight(plan_path,output,worker,120)
        print(json.dumps([report['status'],report['report']['plan_SHA'],report['exit']]))
        return 0
    if native.sha256(plan_path)!=os.environ.get('FDT_ED_V1146_PLAN') or plan_path!=output/'plan.json':
        raise ValueError('sealed SHA')
    if not p['authorized'] or p['deadline']-p['start']!=900 or p['cutoff']!=p['deadline']-120:
        raise ValueError('new bounded clock required')
    if (output/'owner_started.json').exists() or time.time()>=p['cutoff']:
        raise ValueError('one unexpired profile')
    for name,digest in p['files'].items():
        if native.sha256(Path(name))!=digest:
            raise ValueError('profile pin changed')
    if shutil.disk_usage(ROOT).free<110*1024**3:
        raise OSError('V1146 minimum start 110 GiB')
    if p.get('device')!='cuda':raise ValueError('GPU contract')
    state=dict(memory=watch.stats,status='PREPARING',owner_pid=os.getpid(),parent_pid=os.getppid(),launches=0)
    with (output/'owner_started.json').open('x') as f:json.dump(state,f)
    child=actual=None
    reason=None
    out=err=None
    lock=Path(native.tempfile.gettempdir())/('fdt_local_supervisor_'+native.hashlib.sha256(str(ROOT).lower().encode()).hexdigest()[:20]+'.lock')
    with FileLock(str(lock),timeout=0):
        try:
            out=(output/'worker.stdout.log').open('xb')
            err=(output/'worker.stderr.log').open('xb')
            watch.check(True)
            child=subprocess.Popen([sys.executable,'-B','-X','utf8',str(worker),'--plan',str(plan_path),
                                    '--output',str(output)],cwd=ROOT,stdin=subprocess.DEVNULL,
                                    stdout=out,stderr=err,creationflags=native._no_window())
            launched_at=time.time()
            state.update(status='RUNNING',launches=1,worker_proxy_pid=child.pid)
            while child.poll() is None:
                watch.check()
                progress=io.load_json(output/'progress.json') or {}
                state['progress']=progress
                state['observed_at']=time.time()
                io.atomic_json(output/'state.json',state)
                if actual is None:
                    candidates=native.owned_descendants(child.pid)
                    for row in candidates:
                        command=(row.get('CommandLine') or '').lower().replace('\\','/')
                        if (row.get('ParentProcessId')==child.pid and row.get('CreationDate')
                                and row.get('ExecutablePath') and Path(native.invoked_script(command) or '').name==worker.name and all(str(x).lower().replace('\\','/') in command for x in (worker,plan_path,output))):
                            actual=dict(row,identity_verified=True)
                            state['actual']=actual
                            break
                if time.time()>=p['cutoff']:
                    reason='fixed analysis cutoff'
                    break
                if shutil.disk_usage(ROOT).free<102*1024**3:
                    reason='C 100GiB plus 2GiB reserve'
                    break
                if owned_output_bytes(output)>p['max_output_bytes']:
                    reason='analysis output cap'
                    break
                if (output/'STOP').exists():
                    reason='cooperative STOP'
                    break
                if time.time()-progress.get('time',launched_at)>120:
                    reason='fixed 120sec progress publication stall'
                    break
                time.sleep(.5)
        except BaseException as error:
            reason=repr(error)
        finally:
            if child is not None:
                if reason:
                    try: io.atomic_text(output/'STOP',reason)
                    except BaseException: pass
                try:
                    if reason:
                        exit_info=native.cleanup_owned_after_exception(child,output,worker,plan_path,output,ROOT,actual,reason)['exit_verification']
                    else:
                        exit_info=native.verify_exit(child,worker,plan_path,output,ROOT,actual,terminate=False)
                        if not exit_info.get('all_owned_processes_gone'):
                            exit_info=native.cleanup_owned_after_exception(child,output,worker,plan_path,output,ROOT,actual,'unconfirmed natural exit')['exit_verification']
                except BaseException as error:
                    try:
                        exit_info=native.cleanup_owned_after_exception(child,output,worker,plan_path,output,ROOT,actual,str(error))['exit_verification']
                    except BaseException as final_error:
                        exit_info=dict(all_owned_processes_gone=False,error=repr(final_error))
                if (output/'memory_stop.json').exists():reason=reason or 'memory stop'
                if state.get('progress',{}).get('memory',{}).get('failure'):reason=reason or 'memory stop'
                state.update(exit=exit_info,exit_code=child.poll(),reason=reason)
                state['status']=('UNCONFIRMED_EXIT' if not exit_info.get('all_owned_processes_gone')
                                 else 'STOPPED' if reason else 'COMPLETE' if child.returncode==0 and actual and (output/'result.json').exists() else 'FAILED')
            else:
                state.update(status='FAILED_BEFORE_POPEN',reason=reason)
            if out:out.close()
            if err:err.close()
            io.atomic_json(output/'final_status.json',state)
    return 0 if state['status']=='COMPLETE' else 2


if __name__=='__main__':
    raise SystemExit(main())
