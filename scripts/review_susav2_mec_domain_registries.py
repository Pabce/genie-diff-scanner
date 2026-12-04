#!/usr/bin/env python3
"""Saved actual owning XML, constant, alias and loaded-image-map audit."""
from pathlib import Path
import gzip,json,xml.etree.ElementTree as ET
from susav2_mec_domain_common import ROOT,BASE,read,sha,slot
from susav2_mec_domain_source_bridge import verify
from genie_diff_scanner.inventory.native import atomic_json

def main():
    f=read(BASE/'pure-v3/inputs.json');files={};groups=[]
    with slot('saved owning XML/readback/loaded-image audit'):
        for folder in ('native-v1','native-gauss3-v1','native-gauss3-fd-v1'):
            expected=None;count=0
            for path in sorted((BASE/folder/'cache').glob('*.json')):
                receipt=read(path);archive=path.with_suffix('.json.gz');assert sha(archive)==receipt['output_sha256'];raw=json.loads(gzip.decompress(archive.read_bytes()));h,v=raw
                images=receipt['loaded_image_hashes']
                assert set(images)=={p for p in h['loaded_images'] if Path(p).is_file()}
                if expected is None:expected=images;verify(expected)
                else:assert images==expected,'Loaded image map/content varies within observer profile'
                assert h['alpha']==f['constants']['alpha'] and h['gf']==f['constants']['fermi_constant']
                assert h['algorithm']=='genie::SuSAv2MECPXSec' and h['config']=='Default'
                assert h['integrator_algorithm']=='genie::MECXSec' and h['integrator_configuration']=='Default'
                model_path=Path(h['resolved_xml']['ModelConfiguration.xml']);event_path=Path(h['resolved_xml']['EventGenerator.xml'])
                model=[n for n in ET.parse(model_path).iter('param') if n.attrib.get('name')=='XSecModel@genie::EventGenerator/MEC-EM'];assert len(model)==1 and model[0].text.strip()=='genie::SuSAv2MECPXSec/Default'
                events=[n for n in ET.parse(event_path).iter('param_set') if n.attrib.get('name')=='MEC-EM'];assert len(events)==1
                lst=[n for n in events[0].iter('param') if n.attrib.get('name')=='ILstGen'];assert len(lst)==1 and lst[0].text.strip()=='genie::MECInteractionListGenerator/EM-Default'
                assert h['interaction_list_registry']['is-EM']['value'] and not h['interaction_list_registry']['SetDiNucleonCodeEM']['value']
                assert v['inclusive_interaction_count']==1 and v['native_threshold']==v['final_mass']==f['constants']['final_mass']
                overrides=receipt['request']['overrides'];assert v['kf_reference']==overrides.get('kf:1000060120',.228) and v['kf_target']==overrides.get('kf:1000200400',.241)
                assert h['em_q2_min']==v['applied_q2_cut']==overrides.get('cut:EM-Q2-min',.02)
                assert h['optional_kinematics_added']==('cut:EM-Q2-min' in overrides)
                for p in (path,archive,model_path,event_path):files[str(p)]=sha(p)
                count+=1
            assert count>0;groups.append(dict(observer=folder,requests=count,loaded_files=len(expected),owning_model='genie::SuSAv2MECPXSec/Default',owning_list='genie::MECInteractionListGenerator/EM-Default'));print('Saved registry audit',groups[-1],flush=True)
        out=BASE/'saved-registry-review-v1';out.mkdir(exist_ok=True)
        atomic_json(out/'result.json',dict(passed=True,groups=groups,requests=sum(g['requests'] for g in groups),native_density_calls=0,files=files))
if __name__=='__main__':main()
