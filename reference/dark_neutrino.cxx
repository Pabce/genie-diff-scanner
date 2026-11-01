// Native Bertuzzo observer with an explicit four-element mixing configuration.
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <TSystem.h>
#include <TDatabasePDG.h>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good()||std::string(argv[1])!="Bertuzzo")throw std::runtime_error("dark_neutrino Bertuzzo INPUT NEW_OUTPUT NativeLibrary=PATH Mixing0=V Mixing1=V Mixing2=V Mixing3=V [XML=V]");
 std::map<std::string,std::string>args;
 for(int i=4;i<argc;++i){std::string t=argv[i];auto eq=t.find('=');if(eq==std::string::npos||!args.emplace(t.substr(0,eq),t.substr(eq+1)).second)throw std::runtime_error("Malformed/duplicate argument");}
 for(auto key:{"NativeLibrary","Mixing0","Mixing1","Mixing2","Mixing3"})if(!args.count(key))throw std::runtime_error("Explicit safe mixing profile required");
 if(gSystem->Load(args.at("NativeLibrary").c_str())<0)throw std::runtime_error("Optional native library unavailable");
 auto*run=RunOpt::Instance();run->SetTuneName("GDNu20_01a_00_000");run->SetEventGeneratorList("Default");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();auto*mix=pool->CommonList("Dark","Mixing");auto*mass=pool->CommonList("Dark","Masses");if(!mix||!mass)throw std::runtime_error("Missing Dark common registries");
 mix->UnLock();mix->InhibitItemLocks();mass->UnLock();mass->InhibitItemLocks();
 mix->Set(Algorithm::BuildParamVectSizeKey("Dark-Mixings2"),4);
 for(int i=0;i<4;++i){double v=std::stod(args.at("Mixing"+std::to_string(i)));if(!std::isfinite(v)||v<0)throw std::runtime_error("Invalid mixing");mix->Set(Algorithm::BuildParamVectKey("Dark-Mixings2",i),v);}
 for(const auto&item:args){const auto&key=item.first;if(key=="NativeLibrary"||key=="Mixing0"||key=="Mixing1"||key=="Mixing2"||key=="Mixing3")continue;
  if(key=="Dark-Mixing-ForceUnitarity"){if(item.second!="True"&&item.second!="False")throw std::runtime_error("Explicit boolean required");mix->Set(key,item.second=="True");continue;}
  double v=std::stod(item.second);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");
  if(key=="Dark-Alpha"||key=="Dark-KineticMixing")mix->Set(key,v);
  else if(key=="Dark-NeutrinoMass"||key=="Dark-MediatorMass"){if(v<0)throw std::runtime_error("Negative mass");mass->Set(key,v);}
  else throw std::runtime_error("Unknown override");
 }
 mix->RestoreItemLocks();mix->Lock();mass->RestoreItemLocks();mass->Lock();
 auto*pdg=PDGLibrary::Instance();
 // Installed PDGLibrary lacks the optional constructor branch. Reproduce its
 // exact AddDarkSector particle definitions through the public ROOT database,
 // using the actual resolved CommonDark mass registry. No installed mutation.
 for(int code:{kPdgDarkNeutrino,kPdgAntiDarkNeutrino,kPdgDNuMediator}){
  const bool mediator=code==kPdgDNuMediator;double expected=mass->GetDouble(mediator?"Dark-MediatorMass":"Dark-NeutrinoMass");
  const char*name=mediator?"Z_D":code==kPdgDarkNeutrino?"nu_D":"nu_D_bar";
  const char*title=mediator?"Z_{D}":code==kPdgDarkNeutrino?"#nu_{D}":"#bar{#nu}_{D}";
  if(!pdg->Find(code,false))pdg->DBase()->AddParticle(name,title,expected,true,0.,0,"DarkNeutrino",code);
  if(!pdg->Find(code,false)||pdg->Find(code)->Mass()!=expected)throw std::runtime_error("Explicit native-source PDG extension mismatch");
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::BertuzzoDNuCOHPXSec","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Native factory unavailable");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"mixing_registry\":";registry(out,*mix);out<<",\"mass_registry\":";registry(out,*mass);out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"pdg_dark_mass\":"<<pdg->Find(kPdgDarkNeutrino)->Mass()<<",\"pdg_mediator_mass\":"<<pdg->Find(kPdgDNuMediator)->Mass()<<",\"alpha_em\":"<<constants::kAem<<",\"fm_unit\":"<<units::fm<<",\"explicit_four_element_mixing\":true,\"reference_pdg_extension\":true,\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonDark.xml","CommonParam.xml","master_config.xml","ModelConfiguration.xml","BertuzzoDNuCOHPXSec.xml","COHDNuXSec.xml","EngelFormFactor.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,probe;double energy,outgoing;size_t count=0;
 while(in>>target>>probe>>energy>>outgoing){
  if((std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||!std::isfinite(energy)||energy<=0||!std::isfinite(outgoing)||outgoing<pdg->Find(kPdgDarkNeutrino)->Mass())throw std::runtime_error("Invalid state row");
  InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(0);ProcessInfo proc(kScCoherentElastic,kIntDarkNC);Interaction state(init,proc);double m=state.InitState().Tgt().Mass(),md=pdg->Find(kPdgDarkNeutrino)->Mass(),momentum=std::sqrt(outgoing*outgoing-md*md),te=energy+m-outgoing,q2=2*m*(te-m);
  if(!std::isfinite(momentum)||!std::isfinite(te)||!std::isfinite(q2))throw std::runtime_error("Nonfinite derived state");
  // Only E and |p| enter the native validity predicate. Density uses Q2 and TE;
  // no sampled angle or event record is introduced by this observer.
  state.KinePtr()->SetFSLeptonP4(0,0,momentum,outgoing);state.KinePtr()->SetHadSystP4(0,0,energy-momentum,te);state.KinePtr()->SetQ2(q2);
  bool process=xs->ValidProcess(&state),kin=xs->ValidKinematics(&state);double value=xs->XSec(&state,kPSEDNufE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native density");
  out<<"{\"value\":"<<value<<",\"target_mass\":"<<m<<",\"pdg_dark_mass\":"<<md<<",\"q2\":"<<q2<<",\"target_energy\":"<<te<<",\"threshold\":"<<state.PhaseSpace().Threshold()<<",\"valid_process\":"<<(process?"true":"false")<<",\"valid_kinematics\":"<<(kin?"true":"false")<<"}\n";
  if(++count%20==0){out.flush();std::cout<<"Dark-neutrino native progress "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"Dark-neutrino complete "<<count<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
