// Development-only legacy SPP predicate/composition oracle. Native source unchanged.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/Interaction/SppChannel.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Physics/Resonance/XSection/ReinSehgalSPPPXSec.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: res_spp Default|ChildNoPauli INPUT OUTPUT [KEY=VALUE ...]");
 std::string profile=argv[1];if(profile!="Default"&&profile!="ChildNoPauli")throw std::runtime_error("Unknown profile");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::set<std::string> allowed={"RES-Zeta","RES-Omega","RES-Ma","RES-Mv","Wcut","MaxNWidthForN0Res","MaxNWidthForN2Res","MaxNWidthForGNRes","RES-CC-XSecScale","RES-NC-XSecScale","CKM-Vud","WeinbergAngle"};
 auto*reg=AlgConfigPool::Instance()->CommonList("Param","Tunable");reg->UnLock();reg->InhibitItemLocks();

 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');auto key=s.substr(0,eq);if(key=="ResonanceNameList")reg->Set(key,s.substr(eq+1));else if(allowed.count(key))reg->Set(key,std::stod(s.substr(eq+1)));else throw std::runtime_error("Unknown override");}reg->RestoreItemLocks();reg->Lock();
 std::unique_ptr<ReinSehgalSPPPXSec> owned;
 const Algorithm*model=nullptr;
 if(profile=="ChildNoPauli"){
   // Isolate the selector in the parent registry: a global alg-valued Tunable
   // key is inherited by the selected child too and can cause recursion.
   Registry config(*AlgConfigPool::Instance()->FindRegistry("genie::ReinSehgalSPPPXSec","Default"));config.UnLock();config.InhibitItemLocks();config.Set("SingleRESDiffXSecAlg",RgAlg("genie::ReinSehgalRESPXSec","NoPauliBlock"));config.RestoreItemLocks();config.Lock();
   owned=std::make_unique<ReinSehgalSPPPXSec>();owned->Configure(config);model=owned.get();
 }else model=AlgFactory::Instance()->GetAlgorithm("genie::ReinSehgalSPPPXSec","Default");
 const auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);const auto*child=dynamic_cast<const XSecAlgorithmI*>(model->SubAlg("SingleRESDiffXSecAlg"));
 const char*names[]={"P33(1232)","S11(1535)","D13(1520)","S11(1650)","D13(1700)","D15(1675)","S31(1620)","D33(1700)","P11(1440)","P33(1600)","P13(1720)","F15(1680)","P31(1910)","P33(1920)","F35(1905)","F37(1950)","P11(1710)","F17(1970)"};
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"profile\":"<<quote(profile)<<",\"registry\":";registry(out,model->GetConfig());out<<",\"child_registry\":";registry(out,child->GetConfig());out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"branching_ratios\":[";for(int r=0;r<18;++r){if(r)out<<',';out<<SppChannel::BranchingRatio(utils::res::FromString(names[r]));}
 out<<"],\"isospin_weights\":[";for(int channel=1;channel<=14;++channel){if(channel>1)out<<',';out<<'[';for(int r=0;r<18;++r){if(r)out<<',';out<<SppChannel::IsospinWeight(static_cast<SppChannel_t>(channel),utils::res::FromString(names[r]));}out<<']';}
 out<<"],\"resolved_xml\":{";bool first=true;for(auto name:{"CommonParam.xml","ReinSehgalSPPPXSec.xml","ReinSehgalSPPXSec.xml","ReinSehgalRESPXSec.xml","ReinSehgalRESXSecFast.xml","RSHelicityAmplModelCC.xml","RSHelicityAmplModelNCp.xml","RSHelicityAmplModelNCn.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int channel,res,skip,probe;double energy,w,q2;size_t count=0;
 while(in>>channel>>res>>skip>>probe>>energy>>w>>q2){
  if(channel<1||channel>14||res< -1||res>17||skip<0||skip>3)throw std::runtime_error("Invalid row");
  auto ch=static_cast<SppChannel_t>(channel);bool cc=channel<=3||(channel>=8&&channel<=10);int hit=SppChannel::InitStateNucleon(ch),nuc=SppChannel::FinStateNucleon(ch),pion=SppChannel::FinStatePion(ch);
  std::unique_ptr<Interaction> state(cc?Interaction::RESCC(hit==2212?1000010010:1000000010,hit,probe,energy):Interaction::RESNC(hit==2212?1000010010:1000000010,hit,probe,energy));
  state->ProcInfoPtr()->Set(kScSinglePion,cc?kIntWeakCC:kIntWeakNC);state->SetBit(kIAssumeFreeNucleon);state->ExclTagPtr()->SetNNucleons(nuc==2212,nuc==2112);state->ExclTagPtr()->SetNPions(pion==211,pion==111,pion==-211);state->ExclTagPtr()->SetResonance(res<0?kNoResonance:utils::res::FromString(names[res]));state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q2);
  if(skip&1)state->SetBit(kISkipProcessChk);if(skip&2)state->SetBit(kISkipKinematicChk);
  double value=xs->XSec(state.get(),kPSWQ2fE);
  out<<"{\"value\":";if(std::isfinite(value))out<<value;else out<<"null";out<<",\"channel\":"<<SppChannel::FromInteraction(state.get())<<",\"parent_valid_process\":"<<(xs->ValidProcess(state.get())?"true":"false")<<",\"parent_valid_kinematics\":"<<(xs->ValidKinematics(state.get())?"true":"false")<<",\"child_valid_process\":"<<(child->ValidProcess(state.get())?"true":"false")<<"}\n";
  if(++count%1000==0){out.flush();std::cout<<"Legacy SPP progress "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"Legacy SPP complete "<<count<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
