// Development-only direct native calls, one immutable parameter vector/process.
// No upstream algorithms are reproduced here; GENIE owns every reference value.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

int main(int argc, char **argv) try {
  if(argc<4)throw std::runtime_error("usage: leptonic MODEL INPUT OUTPUT [KEY=VALUE ...]");
  const std::string model=argv[1];
  if(model!="NuElectronPXSec" && model!="IMDAnnihilationPXSec")throw std::runtime_error("Unsupported model");
  if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("NuEElastic");
  run->EnableBareXSecPreCalc(false);run->BuildTune();
  auto *pool=AlgConfigPool::Instance();
  const std::string integrator=model=="NuElectronPXSec"?"genie::NuElectronXSec":"genie::IMDXSec";
  for(int n=4;n<argc;++n) {
    const std::string token=argv[n];const auto eq=token.find('=');
    if(eq==std::string::npos)throw std::runtime_error("Malformed override");
    const std::string key=token.substr(0,eq),value=token.substr(eq+1);
    const bool weak=key=="WeinbergAngle"||key=="FermiConstant"||key=="FineStructureConstant";
    Registry *r=weak?pool->CommonList("Param","WeakInt"):pool->FindRegistry(integrator,"Default");
    if(!r||!r->Exists(key))throw std::runtime_error("Unknown override: "+key);
    r->UnLock();r->InhibitItemLocks();
    if(r->ItemType(key)==kRgDbl)r->Set(key,std::stod(value));
    else if(r->ItemType(key)==kRgInt)r->Set(key,std::stoi(value));
    else if(r->ItemType(key)==kRgStr)r->Set(key,value);
    else throw std::runtime_error("Unsupported override type");
    r->RestoreItemLocks();r->Lock();
  }
  const auto *alg=AlgFactory::Instance()->GetAlgorithm("genie::"+model,"Default");
  const auto *xs=dynamic_cast<const XSecAlgorithmI*>(alg);
  if(!xs)throw std::runtime_error("Native algorithm unavailable");
  std::ifstream in(argv[2]);if(!in)throw std::runtime_error("Input unavailable");
  std::ofstream out(argv[3]);out<<std::setprecision(17);
  out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());
  out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
  out<<",\"electron_mass\":"<<constants::kElectronMass<<",\"muon_mass\":"<<constants::kMuonMass
     <<",\"fermi_constant\":"<<constants::kGF<<",\"pdg_electron_mass\":"<<PDGLibrary::Instance()->Find(11)->Mass()
     <<",\"pdg_muon_mass\":"<<PDGLibrary::Instance()->Find(13)->Mass()<<",\"nb_per_GeV2\":"<<1/units::nb
     <<",\"epsilon\":"<<controls::kASmallNum<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())
     <<",\"resolved_common_param\":"<<quote(utils::xml::GetXMLFilePath("CommonParam.xml"))
     <<",\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
  out<<"]}\n";
  int target,probe,assume,total;double energy,y;size_t count=0;
  while(in>>target>>probe>>energy>>y>>assume>>total) {
    if(!std::isfinite(energy)||energy<=0||!std::isfinite(y))throw std::runtime_error("Invalid numeric input");
    if(model=="NuElectronPXSec" && std::abs(probe)!=12 && std::abs(probe)!=14 && std::abs(probe)!=16)throw std::runtime_error("Invalid NuElectron probe");
    if(model=="IMDAnnihilationPXSec" && probe!=-12)throw std::runtime_error("Invalid IMD annihilation probe");
    InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(0);
    ProcessInfo process(model=="NuElectronPXSec"?kScNuElectronElastic:kScIMDAnnihilation,
        model=="NuElectronPXSec"?(std::abs(probe)==12?kIntWeakMix:kIntWeakNC):kIntWeakCC);
    Interaction interaction(init,process);interaction.KinePtr()->Sety(y);
    if(assume)interaction.SetBit(kIAssumeFreeElectron);
    auto limits=interaction.PhaseSpace().Limits(kKVy);
    const double value=xs->XSec(&interaction,kPSyfE);
    const double integral=total?xs->Integral(&interaction):0.;
    out<<"{\"target\":"<<target<<",\"target_Z\":"<<interaction.InitState().Tgt().Z()
       <<",\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"y\":"<<y<<",\"assume_free\":"<<assume
       <<",\"value\":"<<value<<",\"total_requested\":"<<(total?"true":"false")<<",\"native_total\":"<<integral
       <<",\"fs_mass\":"<<interaction.FSPrimLepton()->Mass()<<",\"native_y_bounds\":["<<limits.min<<','<<limits.max
       <<"],\"threshold\":"<<interaction.PhaseSpace().Threshold()<<"}\n";
    if(++count%100==0){out.flush();std::cout<<"Native leptonic progress "<<count<<" points\n"<<std::flush;}
  }
  if(!in.eof()||!out)throw std::runtime_error("Input/output failure");
  std::cout<<"Native leptonic complete: "<<count<<" points\n";
  return 0;
}catch(const std::exception &error){std::cerr<<error.what()<<'\n';return 2;}
