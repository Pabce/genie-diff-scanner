// Development-only fresh-configuration empirical MEC oracle; GENIE read-only.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("usage: mec_empirical Empirical POINTS NEW_OUTPUT [consumer::key=value]");
 const std::string request=argv[1];if(request!="Empirical"&&request!="EmpiricalG18")throw std::runtime_error("Explicit empirical profile required");
 auto*run=RunOpt::Instance();run->SetTuneName(request=="EmpiricalG18"?"G18_10a_00_000":"G21_11a_00_000");run->SetEventGeneratorList("MEC");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto equal=arg.rfind('='),scope=arg.find("::");if(equal==std::string::npos||scope==std::string::npos||scope>equal)throw std::runtime_error("Bad override");
  auto consumer=arg.substr(0,scope),key=arg.substr(scope+2,equal-scope-2),value=arg.substr(equal+1);Registry*r=nullptr;
  if(consumer=="model")r=pool->FindRegistry("genie::EmpiricalMECPXSec2015","Default");
  else if(consumer=="kinematics")r=pool->CommonList("Param","Kinematics");else throw std::runtime_error("Unknown consumer");
  if(!r)throw std::runtime_error("Missing registry");r->UnLock();r->InhibitItemLocks();
  if(key=="IntegrateForReweighting"){if(value!="bool:true"&&value!="bool:false")throw std::runtime_error("Explicit bool required");r->Set(key,value=="bool:true");}else r->Set(key,std::stod(value));
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::EmpiricalMECPXSec2015","Default");auto*model=dynamic_cast<const XSecAlgorithmI*>(alg);if(!model)throw std::runtime_error("Missing model");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O failure");out<<std::setprecision(17);
 auto*kinematics=pool->CommonList("Param","Kinematics");
 out<<"{\"algorithm\":\"genie::EmpiricalMECPXSec2015\",\"registry\":";registry(out,alg->GetConfig());out<<",\"kinematics_registry\":";if(kinematics)registry(out,*kinematics);else out<<"null";out<<",\"effective_em_q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<",\"em_cut_source\":"<<quote(kinematics?"CommonParam/Kinematics/EM-Q2-min":"native_missing_common_list_default");
 out<<",\"selected_qe_registries\":{";bool first=true;for(auto current:{"CC","NC","EM"}){if(!first)out<<',';first=false;out<<quote(current)<<':';registry(out,alg->SubAlg(std::string("XSecModel-QEL-")+current)->GetConfig());}
 out<<"},\"alpha\":"<<constants::kAem<<",\"resolved_xml\":{";first=true;for(auto name:{"CommonParam.xml","EmpiricalMECPXSec2015.xml","MECXSec.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,probe,cluster,mode;std::string current;double energy,x,y;size_t count=0;
 while(in>>target>>probe>>current>>cluster>>energy>>x>>y>>mode){
  if(current!="CC"&&current!="NC"&&current!="EM")throw std::runtime_error("Bad current");if(cluster!=kPdgClusterNN&&cluster!=kPdgClusterNP&&cluster!=kPdgClusterPP)throw std::runtime_error("Explicit cluster required");
  std::unique_ptr<Interaction>state(current=="CC"?Interaction::MECCC(target,cluster,probe,energy):current=="NC"?Interaction::MECNC(target,cluster,probe,energy):Interaction::MECEM(target,cluster,probe,energy));
  const double mi=state->InitState().Probe()->Mass(),mf=state->FSPrimLepton()->Mass();
  state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,std::sqrt(std::max(0.,energy*energy-mi*mi)),energy));
  state->KinePtr()->SetW(x);state->KinePtr()->SetQ2(y);double value=0,proton=0,neutron=0;
  if(mode==0)value=model->XSec(state.get(),kPSWQ2fE);
  else if(mode==1){state->KinePtr()->SetKV(kKVTl,x);state->KinePtr()->SetKV(kKVctl,y);value=model->XSec(state.get(),kPSTlctl);}
  else if(mode==2){
   auto*qe=dynamic_cast<const XSecAlgorithmI*>(alg->SubAlg("XSecModel-QEL-"+current));if(!qe)throw std::runtime_error("Missing selected QE");
   for(auto hit:{kPdgProton,kPdgNeutron}){
    if(current=="CC"&&((probe>0&&hit==kPdgProton)||(probe<0&&hit==kPdgNeutron)))continue;
    std::unique_ptr<Interaction>child(current=="CC"?Interaction::QELCC(target,hit,probe,energy):current=="NC"?Interaction::QELNC(target,hit,probe,energy):Interaction::QELEM(target,hit,probe,energy));
    double total=qe->Integral(child.get());if(hit==kPdgProton)proton=total;else neutron=total;
   }
   value=model->Integral(state.get());
  }else throw std::runtime_error("Bad coordinate/method mode");
  if(!std::isfinite(value)||!std::isfinite(proton)||!std::isfinite(neutron))throw std::runtime_error("Nonfinite native result");
  out<<"{\"target\":"<<target<<",\"probe\":"<<probe<<",\"current\":"<<quote(current)<<",\"cluster\":"<<cluster<<",\"energy\":"<<energy<<",\"input_x\":"<<x<<",\"input_y\":"<<y<<",\"mode\":"<<mode<<",\"w\":"<<state->Kine().W()<<",\"q2\":"<<state->Kine().Q2()<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"cluster_mass\":"<<PDGLibrary::Instance()->Find(cluster)->Mass()<<",\"hit_p4_mass\":"<<state->InitState().Tgt().HitNucP4().M()<<",\"rest_energy\":"<<state->InitState().ProbeE(kRfHitNucRest)<<",\"value\":"<<value<<",\"selected_proton_total\":"<<proton<<",\"selected_neutron_total\":"<<neutron<<"}\n";
  if(++count%250==0){out.flush();std::cout<<"Empirical native progress "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");std::cout<<"Empirical native complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
