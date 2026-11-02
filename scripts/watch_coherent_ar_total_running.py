#!/usr/bin/env python3
"""Read-only live process inventory; mutable and separate from science identity."""
from pathlib import Path
import datetime,json,os,subprocess,time
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar/full-total-continuation-v1'
coordinators=('run_coherent_ar_total_native_fd.py','run_coherent_ar_total_rule_refinement.py','run_coherent_ar_total_operators.py','run_coherent_ar_total_transfer96_refinement.py')
drivers=('run_coherent_ar_total_isolated.py','run_coherent_ar_total_refinement_isolated.py','refine_coherent_ar_total_panels_grouped.py','refine_coherent_ar_total_panels.py')
workers=('coherent_ar_total_isolated_worker.py','coherent_ar_total_isolated_refinement_worker.py')
native=('/out/reference/coherent_ar_projection','/out/reference/coherent_ar_total_chart')
last=None;last_pulse=0.
while True:
    raw=subprocess.check_output(['ps','-axo','pid=,ppid=,pgid=,etime=,command='],text=True);processes=[]
    for line in raw.splitlines():
        fields=line.strip().split(None,4)
        if len(fields)!=5:continue
        pid,ppid,pgid,elapsed,command=fields
        role=None
        if any(n in command for n in coordinators):role='coordinator'
        elif any(n in command for n in workers):role='isolated_worker'
        elif any(n in command for n in drivers):role='stage_driver'
        elif any(n in command for n in native):role='native_worker'
        program=command.split(None,1)[0]
        actual_python=Path(program).name.startswith('python')
        actual_native=program.startswith(str(ROOT/'out/reference/'))
        if role and (actual_python or actual_native):processes.append(dict(pid=int(pid),ppid=int(ppid),pgid=int(pgid),elapsed=elapsed,command=command,role=role))
    groups=sorted(set(p['pgid'] for p in processes))
    result=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),active=bool(processes),processes=processes,
        coordinator_pgids=sorted(set(p['pgid'] for p in processes if p['role']=='coordinator')),
        isolated_worker_pgids=sorted(set(p['pgid'] for p in processes if p['role']=='isolated_worker')),
        stop_pgids=groups,observer=dict(pid=os.getpid(),pgid=os.getpgrp()),
        stop_instructions='On explicit user interruption, refresh this receipt or ps, signal listed isolated worker groups and coordinator groups with SIGTERM. Recheck for remaining listed AR descendants; SIGKILL only if needed. Completed atomic science receipts remain valid; incomplete active native attempt/pure log stays preserved. This observer is read-only and exits after science processes disappear.',
        resume_instructions='Use exact existing coordinator commands with unchanged output directories and source/fixture identities; receipt-checked native cache and per-panel/operator results resume. Never delete a failure/incomplete output to force a restart.',
        resume_commands=[p['command'] for p in processes if p['role']=='coordinator'],
        checkpoint_locations=dict(native=str(BASE/'native-energy-fd-v1'),pure_energy=str(BASE/'pure-rule-energy-v1'),pure_transfer=str(BASE/'pure-rule-transfer-v1'),pure_polar=str(BASE/'pure-rule-polar-v1'),selected_operators=str(BASE/'isolated-selected-v1')),
        scientific_identity=False)
    path=BASE/'RUNNING.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(path)
    key=tuple((p['pid'],p['role']) for p in processes)
    if key!=last or time.monotonic()-last_pulse>30:
        print('AR live inventory updated; coordinator groups',result['coordinator_pgids'],'isolated worker groups',result['isolated_worker_pgids'],flush=True);last=key;last_pulse=time.monotonic()
    if not processes:break
    time.sleep(2)
