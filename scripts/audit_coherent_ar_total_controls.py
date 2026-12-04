#!/usr/bin/env python3
"""Bounded owning XML/cache-state source audit for the deterministic AR total."""
from pathlib import Path
import json,re,subprocess
from direct_native_campaign import sha
from genie_diff_scanner.inventory.native import atomic_json
ROOT=Path(__file__).resolve().parents[1];GENIE=Path('/Users/pbarham/opt/genie-dev');BASE=ROOT/'audit/full-port-execution-2026-10-31/coherent-ar';OUT=BASE/'full-total-continuation-v1/source-controls-cache'
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    commit=subprocess.check_output(['git','-C',str(GENIE),'rev-parse','HEAD'],text=True).strip();assert commit=='b230cbdd6b35bedcd0725cd0962a9ff57d58d695'
    names=['AlvarezRusoCOHPiPXSec.cxx','AlvarezRusoCOHPiPDXSec.cxx','AlvarezRusoCOHPiPDXSec.h','ARConstants.cxx','ARConstants.h','ARSampledNucleus.cxx','AREikonalSolution.cxx','ARWavefunction.cxx','ARWFSolution.cxx','COHXSecAR.cxx']
    paths=[GENIE/'src/Physics/Coherent/XSection'/n for n in names]
    def strip(s):return re.sub(r'/\*.*?\*/|//[^\n]*',lambda m:'\n'*m.group().count('\n'),s,flags=re.S)
    evidence={};reads={}
    patterns=('LoadConfig','GetParam','fLastInteraction','fLastE_pi','SolveWavefunctions','SetKinematics','new ARConstants','new ARSampledNucleus','fWfsolution->Element','COHAR_','massPi','massNucleon','SubAlg','UseLookupTable')
    for path in paths:
        text=path.read_text();active=strip(text)
        evidence[str(path)]=dict(sha256=sha(path),relevant_lines=[dict(line=i,text=line.strip()) for i,line in enumerate(text.splitlines(),1) if any(p in line for p in patterns)])
        reads[path.name]=[dict(line=i,text=line.strip()) for i,line in enumerate(active.splitlines(),1) if 'GetParam' in line]
    for name in names:
        if name!='COHXSecAR.cxx':assert reads[name]==[],(name,reads[name])
    assert len(reads['COHXSecAR.cxx'])==4
    xml=[GENIE/'config'/n for n in ['AlvarezRusoCOHPiPXSec.xml','COHXSecAR.xml']]
    for path in xml:evidence[str(path)]=dict(sha256=sha(path))
    result=dict(passed=True,genie_commit=commit,evidence=evidence,active_parameter_reads=reads,owning_continuous_physics_xml_controls=[],
        dispositions={
            'AlvarezRusoCOHPiPXSec':'LoadConfig actively selects only XSec-Integrator via SubAlg; former Ro/Ma/a4/a5/b4/b5/fPi/fStar reads are block-commented. XSec constructs a direct PDXSec from target A,Z/current/flavour/neutrino sign.',
            'ARConstants':'Default constructor hardcodes current/optical/electroweak inputs and resolves particle masses via native PDG; no registry/config object or active GetParam read. These explicit pure inputs are phase-two constants, not XML coordinates.',
            'UseLookupTable':'Declared bool in XML/registry but absent from active owning native source reads. The direct PDXSec constructs AREikonalSolution; no lookup asset is imported.',
            'COHXSecAR':'gsl-integration-type, gsl-max-eval, gsl-relative-tolerance, split-integral configure the separate stochastic/numerical Integral implementation. This deterministic composition does not claim literal Integral equivalence.',
            'incident_energy':'Physical coordinate E is tested separately. Its derivative is not an XML-gradient qualification.',
        },
        cache_proof={
            'wrapper':'Only fLastInteraction controls the retained PDXSec construction; A,Z,current,flavour,neutrino sign are constructor inputs.',
            'current':'DXSec overwrites E_nu,E_l,theta_l,theta_pi,relative phi and then SetKinematics overwrites Pnu,Pl,Q,Ppi. Decay vertices, direct/crossed nucleon momenta, nuclear current and contraction are recomputed. Only fLastE_pi retains computed wave/stencil fields.',
            'waves':'SolveWavefunctions uses spatial grid from fixed sampled A/Z nucleus, fixed constants/current pion mass and Ppi.E; wave/radial/angular stencils are independent of outgoing-lepton cosine or pion orientation.',
            'exact_group_key':'Contiguous exact A,Z,current,probe,polar order,azimuth order,E,El; constants/PDG/configuration are immutable within each process and exported once. Any key transition creates a fresh retained state; earlier groups are never retrieved from a map.',
            'near_equal_energies':'No 1e-10 approximate reuse across outer energy/El groups or FD energies. Only exactly equal E and El share a wave cache.',
        },scope='Owning default/direct native source call chain at pinned commit, with actual grouped/fresh callback check recorded separately; not whole-tune or unrelated inherited-registry activity proof')
    atomic_json(OUT/'audit.json',result);print('AR owning controls/cache audit passed; active physics XML coordinates: 0',flush=True)
if __name__=='__main__':main()
