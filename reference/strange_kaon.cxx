// Ordinary single-kaon density observer; exact six owning XML controls.
#include <cmath>
#include <fstream>
#include <sstream>
#include <set>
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
 if(argc<4||std::string(argv[1])!="SK"||std::ifstream(argv[3]).good())throw std::runtime_error("strange_kaon SK INPUT NEW_OUTPUT [XML=VALUE]");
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
  std::istringstream row(request);row>>std::ws;if(row.eof())continue;int target,probe,reaction,free;double e,tl,tk,cth,phi;std::string extra;
  if(!(row>>target>>probe>>reaction>>e>>tl>>tk>>cth>>phi>>free)||(row>>extra))throw std::runtime_error("Exactly nine state fields required");
  int A=(target/10)%1000,Z=(target/10000)%1000;
  if(target/100000000!=10||A<=0||Z<0||Z>A||!pdg->Find(target)||reaction<1||reaction>3||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||(free!=0&&free!=1))throw std::runtime_error("Explicit valid target/reaction/probe required");
  for(double v:{e,tl,tk,cth,phi})if(!std::isfinite(v))throw std::runtime_error("Nonfinite state");
  if(e<=0||tl<0||tk<0||cth< -1||cth>1)throw std::runtime_error("Malformed state");
  const int hit=reaction==3?2212:2112,kaon=reaction==2?311:321;const double mass=pdg->Find(hit)->Mass();
  InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,e,e));init.TgtPtr()->SetHitNucPdg(hit);init.TgtPtr()->SetHitNucP4(TLorentzVector(0,0,0,mass));ProcessInfo proc(kScSingleKaon,kIntWeakCC);Interaction state(init,proc);state.ExclTagPtr()->SetStrange(kaon);if(reaction==1)state.ExclTagPtr()->SetNNeutrons(1);else state.ExclTagPtr()->SetNProtons(1);state.KinePtr()->SetKV(kKVTl,tl);state.KinePtr()->SetKV(kKVTk,tk);state.KinePtr()->SetKV(kKVctl,cth);state.KinePtr()->SetKV(kKVphikq,phi);if(free)state.SetBit(kIAssumeFreeNucleon);
  double value=xs->XSec(&state,kPSTkTlctl);
  out<<"{\"value\":";if(std::isfinite(value))out<<value;else out<<"null";
  out<<",\"finite\":"<<(std::isfinite(value)?"true":"false")<<",\"hit_mass\":"<<mass<<",\"lepton_mass\":"<<state.FSPrimLepton()->Mass()<<",\"threshold\":"<<state.PhaseSpace().Threshold()<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(&state)?"true":"false")<<",\"Z\":"<<Z<<",\"N\":"<<A-Z<<"}\n";
  if(++count%100==0){out.flush();std::cout<<"Single-kaon native rows "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"Single-kaon native complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
