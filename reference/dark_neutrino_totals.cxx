// Native Bertuzzo observer with an explicit four-element mixing configuration.
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <vector>
#include <limits>
#include <TSystem.h>
#include <Math/Integrator.h>
#include <Math/Functor.h>
#include "Physics/XSectionIntegration/GSLXSecFunc.h"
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
 if(argc<4||std::ifstream(argv[3]).good()||std::string(argv[1])!="Bertuzzo")throw std::runtime_error("dark_neutrino_totals Bertuzzo INPUT NEW_OUTPUT NativeLibrary=PATH Mixing0=V Mixing1=V Mixing2=V Mixing3=V [XML=V]");
 std::map<std::string,std::string>args;
 for(int i=4;i<argc;++i){std::string t=argv[i];auto eq=t.find('=');if(eq==std::string::npos||!args.emplace(t.substr(0,eq),t.substr(eq+1)).second)throw std::runtime_error("Malformed/duplicate argument");}
 for(auto key:{"NativeLibrary","Mixing0","Mixing1","Mixing2","Mixing3"})if(!args.count(key))throw std::runtime_error("Explicit safe mixing profile required");
 if(gSystem->Load(args.at("NativeLibrary").c_str())<0)throw std::runtime_error("Optional native library unavailable");
 auto*run=RunOpt::Instance();run->SetTuneName("GDNu20_01a_00_000");run->SetEventGeneratorList("Default");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();auto*mix=pool->CommonList("Dark","Mixing");auto*mass=pool->CommonList("Dark","Masses");if(!mix||!mass)throw std::runtime_error("Missing Dark common registries");
 mix->UnLock();mix->InhibitItemLocks();mass->UnLock();mass->InhibitItemLocks();
 mix->Set(Algorithm::BuildParamVectSizeKey("Dark-Mixings2"),4);
 for(int i=0;i<4;++i){double v=std::stod(args.at("Mixing"+std::to_string(i)));if(!std::isfinite(v)||v<0)throw std::runtime_error("Invalid mixing");mix->Set(Algorithm::BuildParamVectKey("Dark-Mixings2",i),v);}
 for(const auto&item:args){const auto&key=item.first;if(key=="NativeLibrary"||key=="Mixing0"||key=="Mixing1"||key=="Mixing2"||key=="Mixing3"||key=="ModelMass"||key=="IntegratorMass"||key=="PDGMass")continue;
  if(key=="Dark-Mixing-ForceUnitarity"){if(item.second!="True"&&item.second!="False")throw std::runtime_error("Explicit boolean required");mix->Set(key,item.second=="True");continue;}
  double v=std::stod(item.second);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");
  if(key=="Dark-Alpha"||key=="Dark-KineticMixing")mix->Set(key,v);
  else if(key=="Dark-NeutrinoMass"||key=="Dark-MediatorMass"){if(v<0)throw std::runtime_error("Negative mass");mass->Set(key,v);}
  else throw std::runtime_error("Unknown override");
 }
 mix->RestoreItemLocks();mix->Lock();mass->RestoreItemLocks();mass->Lock();
 for(const auto&item:std::vector<std::pair<std::string,std::string>>{{"ModelMass","genie::BertuzzoDNuCOHPXSec"},{"IntegratorMass","genie::COHDNuXSec"}})if(args.count(item.first)){
  double value=std::stod(args.at(item.first));if(!std::isfinite(value)||value<0)throw std::runtime_error("Invalid independent mass");auto*r=pool->FindRegistry(item.second,"Default");if(!r)throw std::runtime_error("Missing independent consumer");r->UnLock();r->InhibitItemLocks();r->Set("Dark-NeutrinoMass",value);r->RestoreItemLocks();r->Lock();
 }
 double pdg_mass=args.count("PDGMass")?std::stod(args.at("PDGMass")):mass->GetDouble("Dark-NeutrinoMass");if(!std::isfinite(pdg_mass)||pdg_mass<0)throw std::runtime_error("Invalid PDG mass");
 auto*pdg=PDGLibrary::Instance();
 // Installed PDGLibrary lacks the optional constructor branch. Reproduce its
 // exact AddDarkSector particle definitions through the public ROOT database,
 // using the actual resolved CommonDark mass registry. No installed mutation.
 for(int code:{kPdgDarkNeutrino,kPdgAntiDarkNeutrino,kPdgDNuMediator}){
  const bool mediator=code==kPdgDNuMediator;double expected=mediator?mass->GetDouble("Dark-MediatorMass"):pdg_mass;
  const char*name=mediator?"Z_D":code==kPdgDarkNeutrino?"nu_D":"nu_D_bar";
  const char*title=mediator?"Z_{D}":code==kPdgDarkNeutrino?"#nu_{D}":"#bar{#nu}_{D}";
  if(!pdg->Find(code,false))pdg->DBase()->AddParticle(name,title,expected,true,0.,0,"DarkNeutrino",code);
  if(!pdg->Find(code,false)||pdg->Find(code)->Mass()!=expected)throw std::runtime_error("Explicit native-source PDG extension mismatch");
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::BertuzzoDNuCOHPXSec","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs||alg->Id().Name()!="genie::BertuzzoDNuCOHPXSec"||alg->Id().Config()!="Default"||alg->SubAlg("XSec-Integrator")->Id().Name()!="genie::COHDNuXSec"||alg->SubAlg("XSec-Integrator")->Id().Config()!="Default")throw std::runtime_error("Native factory identity mismatch");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"mixing_registry\":";registry(out,*mix);out<<",\"mass_registry\":";registry(out,*mass);out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"native_xsec_unit\":"<<(1e-38*units::cm2)<<",\"pdg_dark_mass\":"<<pdg->Find(kPdgDarkNeutrino)->Mass()<<",\"pdg_mediator_mass\":"<<pdg->Find(kPdgDNuMediator)->Mass()<<",\"alpha_em\":"<<constants::kAem<<",\"fm_unit\":"<<units::fm<<",\"explicit_four_element_mixing\":true,\"reference_pdg_extension\":true,\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonDark.xml","CommonParam.xml","master_config.xml","ModelConfiguration.xml","BertuzzoDNuCOHPXSec.xml","COHDNuXSec.xml","EngelFormFactor.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif

 out<<"]}\n";int target,probe;double energy;size_t count=0;
 while(in>>target>>probe>>energy){
  if((std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||!std::isfinite(energy)||energy<=0)throw std::runtime_error("Invalid total row");
  InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(0);Interaction original(init,ProcessInfo(kScCoherentElastic,kIntDarkNC));double m=original.InitState().Tgt().Mass(),md=alg->SubAlg("XSec-Integrator")->GetConfig().GetDouble("Dark-NeutrinoMass");
  double value=xs->Integral(&original);if(!std::isfinite(value))throw std::runtime_error("Nonfinite actual native Integral");
  bool above=original.PhaseSpace().IsAboveThreshold(),process=xs->ValidProcess(&original);double lower=0,upper=0,checked=0,error=0;int evaluations=0,status=0;
  if(above&&process){
   Interaction state(original);state.SetBit(kISkipProcessChk);state.SetBit(kISkipKinematicChk);utils::gsl::dXSec_dEDNu_E native_function(xs,&state,md);auto limits=native_function.IntegrationRange();lower=limits.min;upper=limits.max;
   if(!std::isfinite(lower)||!std::isfinite(upper)||upper<lower)throw std::runtime_error("Undefined native range");
   ROOT::Math::Functor1D counted([&](double eo){if(++evaluations>100000)throw std::runtime_error("Diagnostic cap exceeded");double v=native_function(eo);if(!std::isfinite(v))throw std::runtime_error("Nonfinite unchecked native density");return v;});
   ROOT::Math::Integrator ig(counted,ROOT::Math::IntegrationOneDim::kADAPTIVE,std::numeric_limits<double>::max(),1e-5,200);checked=ig.Integral(lower,upper)*(1e-38*units::cm2);error=ig.Error()*(1e-38*units::cm2);status=ig.Status();
   if(!std::isfinite(checked)||!std::isfinite(error)||error<0)throw std::runtime_error("Invalid diagnostic result");
  }
  out<<"{\"value\":"<<value<<",\"diagnostic_value\":"<<checked<<",\"estimated_error\":"<<error<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"target_mass\":"<<m<<",\"pdg_dark_mass\":"<<pdg->Find(kPdgDarkNeutrino)->Mass()<<",\"integrator_mass\":"<<md<<",\"lower\":"<<lower<<",\"upper\":"<<upper<<",\"above_threshold\":"<<(above?"true":"false")<<",\"valid_process\":"<<(process?"true":"false")<<",\"skip_kinematic_check\":true}\n";
  out.flush();std::cout<<"Dark-neutrino actual total "<<++count<<" evaluations "<<evaluations<<" status "<<status<<'\n'<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
