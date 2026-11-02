#!/usr/bin/env python3
"""Checkpointed panel-wise selected-rule operator campaign, no native runtime."""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar/full-total-continuation-v1'
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--modes',nargs='+',choices=['direct','jit','jac','jvp','vjp'],required=True);ap.add_argument('--panels',nargs='+',type=int,default=list(range(6)));ap.add_argument('--timeout',type=int,default=180);args=ap.parse_args()
    assert len(args.modes)<=5 and len(set(args.panels))==len(args.panels) and all(0<=k<6 for k in args.panels)
    # Each child owns the shared lock, pulse, time cap and immutable receipt.
    # Completed children are reused; this controller owns no scientific cache.
    for mode in args.modes:
        for k in args.panels:
            print('AR total operator stage',mode,'panel',k,flush=True)
            command=[sys.executable,'-u',str(ROOT/'scripts/run_coherent_ar_total_isolated.py'),'--out',str(BASE/f'isolated-selected-v1/panel-{k}'),'--fixture',str(BASE/f'selected-fixtures/panel-{k}.json'),'--mode',mode,'--timeout',str(args.timeout)]
            subprocess.run(command,check=True)
    print('Requested AR total panel operators complete',flush=True)
if __name__=='__main__':main()
