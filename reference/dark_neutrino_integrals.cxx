// Native Bertuzzo observer with an explicit four-element mixing configuration.
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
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

 out<<"]}\n";int target,probe,use_native,cap;double energy,qlo,qhi,tolerance;size_t count=0;
 while(in>>target>>probe>>energy>>qlo>>qhi>>use_native>>tolerance>>cap){
  if((std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||!std::isfinite(energy)||energy<=0||!std::isfinite(qlo)||!std::isfinite(qhi)||qlo<0||qhi<qlo||(use_native!=0&&use_native!=1)||!std::isfinite(tolerance)||tolerance<=0||cap<100)throw std::runtime_error("Invalid integral row");
  InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(0);Interaction state(init,ProcessInfo(kScCoherentElastic,kIntDarkNC));double m=state.InitState().Tgt().Mass(),md=alg->SubAlg("XSec-Integrator")->GetConfig().GetDouble("Dark-NeutrinoMass");
  if(!std::isfinite(m)||m<=0||!std::isfinite(md)||md<0)throw std::runtime_error("Invalid integral masses");
  bool above=state.PhaseSpace().IsAboveThreshold(),process=xs->ValidProcess(&state);double lower=0,upper=0,native_lower=0,native_upper=0,value=0,error=0;int evaluations=0,status=0;
  if(above&&process){
   utils::gsl::dXSec_dEDNu_E native_function(xs,&state,md);auto limits=native_function.IntegrationRange();lower=native_lower=limits.min;upper=native_upper=limits.max;
   if(!use_native){lower=std::max(lower,energy-qhi/(2*m));upper=std::min(upper,energy-qlo/(2*m));}
   if(!std::isfinite(lower)||!std::isfinite(upper))throw std::runtime_error("Nonfinite derived integration limits");
   if(upper>lower){
    ROOT::Math::Functor1D fun([&](double eo){if(++evaluations>cap)throw std::runtime_error("Explicit native adaptive cap exceeded");double v=native_function(eo)*(1e-38*units::cm2);double scaled=v*1e18;if(!std::isfinite(v)||!std::isfinite(scaled))throw std::runtime_error("Nonfinite native integral kernel");return scaled;});
    ROOT::Math::Integrator ig(fun,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,tolerance,10000);double result=ig.Integral(lower,upper),estimate=ig.Error();if(!std::isfinite(result)||!std::isfinite(estimate)||estimate<0)throw std::runtime_error("Invalid native integral result/error");value=result/1e18;error=estimate/1e18;status=ig.Status();
   }
  }
  out<<"{\"value\":"<<value<<",\"estimated_error\":"<<error<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"target_mass\":"<<m<<",\"pdg_dark_mass\":"<<pdg->Find(kPdgDarkNeutrino)->Mass()<<",\"integrator_mass\":"<<md<<",\"lower\":"<<lower<<",\"upper\":"<<upper<<",\"native_lower\":"<<native_lower<<",\"native_upper\":"<<native_upper<<",\"above_threshold\":"<<(above?"true":"false")<<",\"valid_process\":"<<(process?"true":"false")<<",\"skip_kinematic_check\":false}\n";
  out.flush();std::cout<<"Dark-neutrino integral progress "<<++count<<" evaluations "<<evaluations<<" status "<<status<<'\n'<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
