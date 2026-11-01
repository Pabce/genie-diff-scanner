// Independent nested adaptive outgoing-lepton projection of ordinary SK density.
#include <cmath>
#include <fstream>
#include <sstream>
#include <set>
#include <Math/Integrator.h>
#include <Math/Functor.h>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="SK"||std::ifstream(argv[3]).good())throw std::runtime_error("strange_kaon_projection SK INPUT NEW_OUTPUT [XML=VALUE]");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("SingleKaon");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=AlgConfigPool::Instance()->FindRegistry("genie::AlamSimoAtharVacasSKPXSec2014","Default");if(!reg)throw std::runtime_error("Missing actual registry");
 const std::set<std::string> keys={"CKM-Vus","PionDecayConstant","SU3-D","SU3-F","AnomMagnMoment-P","AnomMagnMoment-N"};std::set<std::string> used_keys;
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');if(eq==std::string::npos)throw std::runtime_error("Malformed override");auto key=s.substr(0,eq),text=s.substr(eq+1);size_t used=0;double v=std::stod(text,&used);if(!keys.count(key)||used!=text.size()||!std::isfinite(v)||(key=="PionDecayConstant"&&v<=0)||!used_keys.insert(key).second)throw std::runtime_error("Invalid/duplicate override");reg->UnLock();reg->InhibitItemLocks();reg->Set(key,v);reg->RestoreItemLocks();reg->Lock();}
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::AlamSimoAtharVacasSKPXSec2014","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Native factory unavailable");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 auto*pdg=PDGLibrary::Instance();using namespace genie::constants;
 out<<",\"constants\":["<<kGF<<','<<kNeutronMass<<','<<kProtonMass<<','<<pdg->Find(321)->Mass()<<','<<pdg->Find(311)->Mass()<<','<<pdg->Find(3112)->Mass()<<','<<pdg->Find(3212)->Mass()<<','<<pdg->Find(3122)->Mass()<<','<<pdg->Find(221)->Mass()<<','<<kPi0Mass<<','<<kPionMass<<",1,1.1],\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","AlamSimoAtharVacasSKPXSec2014.xml","AlamSimoAtharVacasSKXSec.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";std::string request;size_t count=0;
 while(std::getline(in,request)){
  std::istringstream row(request);row>>std::ws;if(row.eof())continue;int target,probe,reaction,cap;double e,tl,cth,tolerance;std::string extra;
  if(!(row>>target>>probe>>reaction>>e>>tl>>cth>>tolerance>>cap)||(row>>extra))throw std::runtime_error("Exactly eight projection fields required");
  int A=(target/10)%1000,Z=(target/10000)%1000;
  if(target/100000000!=10||A<=0||Z<0||Z>A||!pdg->Find(target)||reaction<1||reaction>3||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16))throw std::runtime_error("Explicit valid target/reaction/probe required");
  for(double v:{e,tl,cth,tolerance})if(!std::isfinite(v))throw std::runtime_error("Nonfinite state");
  if(e<=0||tl<0||cth< -1||cth>1||tolerance<=0||cap<100)throw std::runtime_error("Malformed projection");
  const int hit=reaction==3?2212:2112,kaon=reaction==2?311:321;const double mass=pdg->Find(hit)->Mass();
  InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,e,e));init.TgtPtr()->SetHitNucPdg(hit);init.TgtPtr()->SetHitNucP4(TLorentzVector(0,0,0,mass));ProcessInfo proc(kScSingleKaon,kIntWeakCC);Interaction state(init,proc);state.ExclTagPtr()->SetStrange(kaon);if(reaction==1)state.ExclTagPtr()->SetNNeutrons(1);else state.ExclTagPtr()->SetNProtons(1);state.KinePtr()->SetKV(kKVTl,tl);state.KinePtr()->SetKV(kKVctl,cth);
  const double ml=state.FSPrimLepton()->Mass(),mk=pdg->Find(kaon)->Mass(),m=reaction==3?kProtonMass:kNeutronMass,el=tl+ml,pl=std::sqrt(std::max(0.,el*el-ml*ml)),q2=pl*pl+e*e-2*e*pl*cth,h=e-el+m,w2=h*h-q2;
  const double threshold=state.PhaseSpace().Threshold();double lo=0,hi=0,value=0,error=0,max_inner_error=0;int evaluations=0,outer_status=0,inner_status=0,inner_calls=0;
  if(!std::isfinite(w2)||!std::isfinite(q2)||!std::isfinite(threshold))throw std::runtime_error("Nonfinite derived geometry");
  if(e>threshold&&h>0&&w2>(m+mk)*(m+mk)&&q2>=0){
   if(pl==0||q2==0||std::abs(cth)==1)throw std::runtime_error("Unsupported singular/collinear projection");
   // Solve the quadratic inequality obtained by squaring the literal native
   // constrained kaon cosine. This observer does not use the pure boost map.
   const double d=w2+mk*mk-m*m,qa=w2,qb=-h*d,qc=(d*d+4*q2*mk*mk)/4,disc=qb*qb-4*qa*qc;
   if(disc<0||!std::isfinite(disc))throw std::runtime_error("Invalid native support discriminant");
   const double high_energy=(-qb+std::sqrt(disc))/(2*qa),low_energy=qc/(qa*high_energy);
   lo=std::max(0.,low_energy-mk);hi=std::min(high_energy-mk,e-mk-ml-tl);
   if(hi>lo){
    ROOT::Math::Functor1D outer([&](double tk){state.KinePtr()->SetKV(kKVTk,tk);
     ROOT::Math::Functor1D inner([&](double phi){
      if(++evaluations>cap)throw std::runtime_error("Explicit native evaluation cap exceeded");state.KinePtr()->SetKV(kKVphikq,phi);double v=xs->XSec(&state,kPSTkTlctl);if(!std::isfinite(v))throw std::runtime_error("Nonfinite native density");
      if(evaluations%100000==0)std::cout<<"SK projection native densities "<<evaluations<<'\n'<<std::flush;const double scaled=v*1e13;if(!std::isfinite(scaled))throw std::runtime_error("Nonfinite scaled native density");return scaled;
     });
     ROOT::Math::Integrator ig(inner,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-20,tolerance/10,10000);double v=ig.Integral(0.,2*kPi),er=ig.Error();if(!std::isfinite(v)||!std::isfinite(er)||er<0)throw std::runtime_error("Invalid inner adaptive result");inner_status=std::max(inner_status,ig.Status());if(v!=0)max_inner_error=std::max(max_inner_error,er/std::abs(v));++inner_calls;return v;
    });
    ROOT::Math::Integrator ig(outer,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-20,tolerance,10000);value=ig.Integral(lo,hi)/1e13;error=ig.Error()/1e13;outer_status=ig.Status();
   }
  }
  if(!std::isfinite(value)||!std::isfinite(error)||error<0)throw std::runtime_error("Invalid outer adaptive result");
  out<<"{\"requested_tolerance\":"<<tolerance<<",\"evaluation_cap\":"<<cap<<",\"value\":"<<value<<",\"estimated_outer_error\":"<<error<<",\"max_inner_scaled_error\":"<<max_inner_error<<",\"outer_status\":"<<outer_status<<",\"inner_status\":"<<inner_status<<",\"evaluations\":"<<evaluations<<",\"inner_calls\":"<<inner_calls<<",\"lower_Tk\":"<<lo<<",\"upper_Tk\":"<<hi<<",\"hit_mass\":"<<mass<<",\"lepton_mass\":"<<ml<<",\"threshold\":"<<threshold<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<",\"Z\":"<<Z<<",\"N\":"<<A-Z<<"}\n";
  out.flush();std::cout<<"SK adaptive projection complete "<<++count<<", evaluations "<<evaluations<<'\n'<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"Single-kaon native complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
