// Explicit IntegrateForReweighting=true native empirical MEC profile; GENIE read-only.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <TLorentzVector.h>
#include <Math/IntegratorMultiDim.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Physics/Multinucleon/XSection/MECUtils.h"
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
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("usage: mec_empirical_reweight EmpiricalReweight POINTS NEW_OUTPUT [consumer::key=value]");
 const std::string request=argv[1];if(request!="EmpiricalReweight"&&request!="EmpiricalReweightG18")throw std::runtime_error("Explicit empirical profile required");
 auto*run=RunOpt::Instance();run->SetTuneName(request=="EmpiricalReweightG18"?"G18_10a_00_000":"G21_11a_00_000");run->SetEventGeneratorList("MEC");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 auto*initial=pool->FindRegistry("genie::EmpiricalMECPXSec2015","Default");initial->UnLock();initial->InhibitItemLocks();initial->Set("IntegrateForReweighting",true);initial->RestoreItemLocks();initial->Lock();
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto equal=arg.rfind('='),scope=arg.find("::");if(equal==std::string::npos||scope==std::string::npos||scope>equal)throw std::runtime_error("Bad override");
  auto consumer=arg.substr(0,scope),key=arg.substr(scope+2,equal-scope-2),value=arg.substr(equal+1);Registry*r=nullptr;
  if(consumer=="model")r=pool->FindRegistry("genie::EmpiricalMECPXSec2015","Default");
  else if(consumer=="integrator")r=pool->FindRegistry("genie::MECXSec","Fast");
  else if(consumer=="kinematics")r=pool->CommonList("Param","Kinematics");else throw std::runtime_error("Unknown consumer");
  if(!r)throw std::runtime_error("Missing registry");r->UnLock();r->InhibitItemLocks();
  if(key=="IntegrateForReweighting"){if(value!="bool:true")throw std::runtime_error("This explicit profile requires IntegrateForReweighting=true");r->Set(key,true);}
  else if(consumer=="integrator"&&key=="gsl-integration-type")r->Set(key,value);
  else if(consumer=="integrator"&&key=="gsl-max-eval")r->Set(key,std::stoi(value));
  else r->Set(key,std::stod(value));
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::EmpiricalMECPXSec2015","Default");auto*model=dynamic_cast<const XSecAlgorithmI*>(alg);if(!model)throw std::runtime_error("Missing model");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O failure");out<<std::setprecision(17);
 auto*kinematics=pool->CommonList("Param","Kinematics");
 auto*integrator=AlgFactory::Instance()->GetAlgorithm("genie::MECXSec","Fast");
 out<<"{\"algorithm\":\"genie::EmpiricalMECPXSec2015\",\"registry\":";registry(out,alg->GetConfig());out<<",\"kinematics_registry\":";if(kinematics)registry(out,*kinematics);else out<<"null";out<<",\"effective_em_q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<",\"em_cut_source\":"<<quote(kinematics?"CommonParam/Kinematics/EM-Q2-min":"native_missing_common_list_default");
 out<<",\"integrator_registry\":";registry(out,integrator->GetConfig());
 out<<",\"selected_qe_registries\":{";bool first=true;for(auto current:{"CC","NC","EM"}){if(!first)out<<',';first=false;out<<quote(current)<<':';registry(out,alg->SubAlg(std::string("XSecModel-QEL-")+current)->GetConfig());}
 out<<"},\"alpha\":"<<constants::kAem<<",\"resolved_xml\":{";first=true;for(auto name:{"CommonParam.xml","EmpiricalMECPXSec2015.xml","MECXSec.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,probe,cluster,mode;std::string current;double energy,x,y;size_t count=0;
 while(in>>target>>probe>>current>>cluster>>energy>>x>>y>>mode){
  if(current!="CC"&&current!="NC"&&current!="EM")throw std::runtime_error("Bad current");if(cluster!=kPdgClusterNN&&cluster!=kPdgClusterNP&&cluster!=kPdgClusterPP)throw std::runtime_error("Explicit cluster required");
  std::unique_ptr<Interaction>state(current=="CC"?Interaction::MECCC(target,cluster,probe,energy):current=="NC"?Interaction::MECNC(target,cluster,probe,energy):Interaction::MECEM(target,cluster,probe,energy));
  if(current=="CC"&&((probe>0&&cluster==kPdgClusterPP)||(probe<0&&cluster==kPdgClusterNN)))throw std::runtime_error("CC cluster has no physical recoil species");
  const double recoil=state->RecoilNucleon()->Mass();
  const double mi=state->InitState().Probe()->Mass(),mf=state->FSPrimLepton()->Mass();
  state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,std::sqrt(std::max(0.,energy*energy-mi*mi)),energy));
  state->KinePtr()->SetW(x);state->KinePtr()->SetQ2(y);double value=0,error=0;int numerical_status=0;unsigned int evaluations=0;
  if(mode==0)value=model->XSec(state.get(),kPSWQ2fE);
  else if(mode==1){state->KinePtr()->SetKV(kKVTl,x);state->KinePtr()->SetKV(kKVctl,y);value=model->XSec(state.get(),kPSTlctl);}
  else if(mode==2)value=model->Integral(state.get());
  else if(mode==3){
   if(!(x>0&&x<1&&y>=1000&&y<=10000000))throw std::runtime_error("Mode 3 needs relative tolerance and evaluation budget");
   if(model->ValidProcess(state.get())&&state->PhaseSpace().IsAboveThreshold()){
    double qmax=integrator->GetConfig().GetDouble("NSV-Q3Max"),low=0,cmin=-1;
    if(energy>=qmax){low=std::sqrt(mf*mf+(energy-qmax)*(energy-qmax))-mf;cmin=std::sqrt(1-qmax*qmax/(energy*energy));}
    double lower[2]={low,cmin},upper[2]={energy-mf,1.};
    state->SetBit(kISkipProcessChk);state->SetBit(kISkipKinematicChk);
    const double factor=1e12;
    genie::utils::mec::gsl::d2Xsec_dTCosth func(model,*state,energy,mf,factor);
    ROOT::Math::IntegratorMultiDim ig(func,ROOT::Math::IntegrationMultiDim::kADAPTIVE,1.,x,static_cast<unsigned int>(y));
    value=ig.Integral(lower,upper)/factor;error=ig.Error()/factor;numerical_status=ig.Status();evaluations=ig.GetIntegrator()->NEval();
   }
  }
  else throw std::runtime_error("Bad coordinate/method mode");
  if(!std::isfinite(value)||!std::isfinite(error))throw std::runtime_error("Nonfinite native result");
  out<<"{\"target\":"<<target<<",\"probe\":"<<probe<<",\"current\":"<<quote(current)<<",\"cluster\":"<<cluster<<",\"energy\":"<<energy<<",\"input_x\":"<<x<<",\"input_y\":"<<y<<",\"mode\":"<<mode<<",\"w\":"<<state->Kine().W()<<",\"q2\":"<<state->Kine().Q2()<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"cluster_mass\":"<<PDGLibrary::Instance()->Find(cluster)->Mass()<<",\"hit_p4_mass\":"<<state->InitState().Tgt().HitNucP4().M()<<",\"recoil_mass\":"<<recoil<<",\"threshold\":"<<state->PhaseSpace().Threshold()<<",\"rest_energy\":"<<state->InitState().ProbeE(kRfHitNucRest)<<",\"value\":"<<value<<",\"numerical_error\":"<<(mode==3?([&](){std::ostringstream v;v<<std::setprecision(17)<<error;return v.str();})():"null")<<",\"numerical_status\":"<<(mode==3?std::to_string(numerical_status):"null")<<",\"numerical_evaluations\":"<<(mode==3?std::to_string(evaluations):"null")<<",\"requested_evaluation_cap\":"<<(mode==3?std::to_string(static_cast<unsigned int>(y)):"null")<<"}\n";
  if(++count%250==0){out.flush();std::cout<<"Empirical native progress "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");std::cout<<"Empirical native complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
