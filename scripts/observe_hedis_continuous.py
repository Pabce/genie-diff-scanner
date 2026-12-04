#!/usr/bin/env python3
"""Bounded LO ordinary-factory HEDIS evidence; no physics promotion by itself."""
import argparse,fcntl,json,os,threading
from pathlib import Path
from direct_native_campaign import DirectCampaign,sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--rho',type=float,default=.03);args=ap.parse_args()
    out=args.output.resolve()
    acquisition=json.loads((ROOT/'audit/full-port-execution-2026-10-31/hedis/source-plan-v1/cteq6-acquisition.json').read_text())
    for f in acquisition['files']:assert sha(f['path'])==f['sha256']
    pdf_dir=Path(acquisition['files'][0]['path']).parent.parent
    os.environ['LHAPDF_DATA_PATH']=str(pdf_dir)+':/opt/homebrew/share/LHAPDF'
    sources=[Path(__file__),ROOT/'reference/hedis_continuous.cxx',ROOT/'reference/catalogue_json.h',ROOT/'scripts/direct_native_campaign.py',ROOT/'out/reference/hedis_continuous-build-command.json',Path('/opt/homebrew/share/LHAPDF/lhapdf.conf'),Path('/opt/homebrew/opt/lhapdf/lib/libLHAPDF.dylib')]
    sources += [Path(f['path']) for f in acquisition['files']]
    sources += [GENIE/'src'/p for p in ('Physics/HEDIS/XSection/HEDISPXSec.cxx','Physics/HEDIS/XSection/HEDISStrucFunc.cxx','Physics/HEDIS/XSection/HEDISStrucFunc.h','Physics/HEDIS/EventGen/HEDISInteractionListGenerator.cxx','Framework/Numerical/BLI2D.cxx','Framework/Interaction/KPhaseSpace.cxx')]
    native=DirectCampaign(out,ROOT/'out/reference/hedis_continuous',sources,genie=GENIE,tune='GHE19_00c_00_000',timeout=180,
        native_profile='ordinary_HEDIS_LO_factory_cteq6_member0;explicit16x16_numerical_override;observer_full_precision_SF;fresh_singleton;table_cache_under_diff_xsec_out;no_event_generation')
    rows=[]
    for probe in (12,-12):
        for hit in (2212,2112):
            for current in (1,2):
                if current==2:
                    channels=[(1,0,1),(2,0,2)]+[(q,1,q) for q in (1,2,3,4,5,-1,-2,-3,-4,-5)]
                else:
                    initial=[(1,0),(1,1),(3,1),(5,1),(-2,1),(-4,1)] if probe>0 else [(2,0),(2,1),(4,1),(-1,1),(-3,1),(-5,1)]
                    channels=[]
                    for q,sea in initial:
                        final=(1,3,5) if abs(q) in (2,4) else (2,4,6)
                        channels += [(q,sea,f*(1 if q>0 else -1)) for f in final]
                for iq,sea,fq in channels:
                    for x,q2 in ((.001,3.),(.1,200.),(.6,3000.)):
                        rows.append([1000010020,hit,probe,current,10000.,x,q2,iq,sea,fq,0])
    raw=native('HEDIS',rows,{'Rho':args.rho})
    header=raw[0];table_dir=Path(header['table_directory']).resolve()
    assert table_dir.is_relative_to(ROOT/'out/hedis-cache')
    tables={str(p):sha(p) for p in sorted(table_dir.glob('*')) if p.is_file()}
    assert len(header['x_knots'])==16 and len(header['q2_knots'])==16
    assert int(header['registry']['NGridX']['value'])==16 and int(header['registry']['NGridQ2']['value'])==16
    assert header['registry']['LHAPDF-set']['value']=='cteq6'
    atomic_json(out/'summary.json',dict(passed=True,scope='native ordinary-factory with explicit full-double-precision SF output facet; distinct from native_text6; no standalone qualification',
        rows=rows,header=header,table_hashes=tables,native_identity=native.identity_hash,lhapdf_data_path=os.environ['LHAPDF_DATA_PATH'],native_rows=len(raw)-1,
        positive_rows=sum(x['value_xq2']>0 for x in raw[1:]),invalid_kinematics=sum(not x['valid_kinematics'] for x in raw[1:])))
    print(f'HEDIS native observer complete: {len(rows)} rows, {len(tables)} tables verified; not physics qualification',flush=True)


if __name__=='__main__':
    stop=threading.Event()
    def pulse():
        while not stop.wait(15):print('HEDIS observer waiting/running; native requests and generated tables preserved',flush=True)
    threading.Thread(target=pulse,daemon=True).start()
    try:
        with (ROOT/'out/full-port-heavy.lock').open('a+') as lock:
            print('HEDIS observer waiting for shared slot',flush=True);fcntl.flock(lock,fcntl.LOCK_EX);main()
    finally:stop.set()
