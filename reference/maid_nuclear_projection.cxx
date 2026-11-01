// Stationary nuclear MAID observer, owning current-state and assume-free bridge.
// Explicit Default/UseRSFallback; actual physical hit four-vector and species counts.
// GENIE b230cbdd / GENIE Collaboration. Linked source remains read-only.
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/ParticleData/BaryonResList.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#define protected public
#include "Physics/Resonance/XSection/MAIDHelicityAmplModelEMp.h"
#undef protected
#define private public
#include "Physics/Resonance/XSection/MAIDRESPXSec.h"
#include "Physics/Resonance/XSection/ReinSehgalRESPXSec.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream&out,double x){if(std::isfinite(x))out<<x;else out<<"null";}
template<class T>void array(std::ostream&out,const T&v){out<<'[';bool first=true;for(auto x:v){if(!first)out<<',';first=false;number(out,x);}out<<']';}

void provider(std::ostream&out,const MAIDHelicityAmplModelEMp*model){
 out<<"{\"algorithm\":"<<quote(model->Id().Name())<<",\"profile\":"<<quote(model->Id().Config())<<",\"neutron\":"<<(model->fUseNeutronAmplitudes?"true":"false")<<",\"amplitude_source\":"<<quote(model->fAmplitudeSource)<<",\"registry\":";registry(out,model->GetConfig());
 out<<",\"apply_width_scale\":"<<(model->fApplyLuisWidthScale?"true":"false")<<",\"apply_p33_width_scale\":"<<(model->fApplyLuisP33WidthScale?"true":"false")<<",\"parameters\":{";
 bool first=true;auto scalar=[&](const char*name,double value){if(!first)out<<',';first=false;out<<quote(name)<<':';number(out,value);};
 scalar("DeltaMass",model->fDeltaMass);scalar("DipoleMass2",model->fDipoleMass2);scalar("LuisWidthScale",model->fLuisWidthScale);
 scalar("AM@P33(1232)",model->fAM0);scalar("AE@P33(1232)",model->fAE0);scalar("AS@P33(1232)",model->fAS0);
 scalar("BetaM@P33(1232)",model->fBetaM);scalar("BetaE@P33(1232)",model->fBetaE);scalar("BetaS@P33(1232)",model->fBetaS);
 scalar("GammaM@P33(1232)",model->fGammaM);scalar("GammaE@P33(1232)",model->fGammaE);scalar("GammaS@P33(1232)",model->fGammaS);scalar("DeltaS@P33(1232)",model->fDeltaS);
 out<<"},\"fits\":{";first=true;
 for(const auto&entry:model->fMAID2007Fits){if(!first)out<<',';first=false;out<<quote(utils::res::AsString(entry.first))<<":{\"has\":["<<(entry.second.a12.has?"true":"false")<<','<<(entry.second.a32.has?"true":"false")<<','<<(entry.second.s12.has?"true":"false")<<"],\"coefficients\":[";bool firstamp=true;
  for(auto fit:{entry.second.a12,entry.second.a32,entry.second.s12}){if(!firstamp)out<<',';firstamp=false;array(out,std::array<double,5>{fit.a0,fit.alpha,fit.a2,fit.a4,fit.beta});}out<<"]}";
 }
 out<<",\"P11(1440)\":{\"has\":[true,false,true],\"coefficients\":[";const auto&a=model->fP11A12;const auto&s=model->fP11S12;
 array(out,std::array<double,5>{a.a0,a.c1,a.c2,a.c4,a.beta});out<<",[0,0,0,0,0],";array(out,std::array<double,5>{s.a0,s.c1,s.c2,s.c4,s.beta});out<<"]}}}";
}

void fallback(std::ostream&out,const ReinSehgalRESPXSec*model){
 const char*names[]={"P33(1232)","S11(1535)","D13(1520)","S11(1650)","D13(1700)","D15(1675)","S31(1620)","D33(1700)","P11(1440)","P33(1600)","P13(1720)","F15(1680)","P31(1910)","P33(1920)","F35(1905)","F37(1950)","P11(1710)","F17(1970)"};
 out<<"{\"algorithm\":"<<quote(model->Id().Name())<<",\"profile\":"<<quote(model->Id().Config())<<",\"registry\":";registry(out,model->GetConfig());out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"proton_provider\":"<<quote(model->SubAlg("HelicityAmplEMpAlg")->Id().Key())<<",\"neutron_provider\":"<<quote(model->SubAlg("HelicityAmplEMnAlg")->Id().Key())<<",\"parameters\":{";
 bool first=true;for(const char*key:{"RES-CC-XSecScale","RES-NC-XSecScale","RES-EM-XSecScale","RES-Zeta","RES-Omega","RES-Ma","RES-Mv","WeinbergAngle","CKM-Vud","Wcut","MaxNWidthForN0Res","MaxNWidthForGNRes","MaxNWidthForN2Res"}){
  if(!first)out<<',';first=false;double v=0.;const std::string k=key;
  if(k=="MaxNWidthForN0Res")v=model->fN0ResMaxNWidths;else if(k=="MaxNWidthForGNRes")v=model->fGnResMaxNWidths;else if(k=="MaxNWidthForN2Res")v=model->fN2ResMaxNWidths;else v=model->GetConfig().GetDouble(key);out<<quote(key)<<':'<<v;
 }
 out<<"},\"options\":{\"weight_bw\":true,\"normalize_bw\":true,\"use_join\":true},\"resonances\":[";
 for(int i=0;i<18;++i){if(i)out<<',';const auto res=utils::res::FromString(names[i]);out<<"{\"name\":"<<quote(names[i])<<",\"mass\":"<<utils::res::Mass(res)<<",\"width\":"<<utils::res::Width(res)<<",\"norm\":"<<utils::res::BWNorm(res,model->fN0ResMaxNWidths,model->fN2ResMaxNWidths,model->fGnResMaxNWidths)<<'}';}
 out<<"],\"constants\":{\"alpha\":"<<constants::kAem<<",\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"photon_test\":"<<constants::kPhotontest<<",\"small_number\":"<<controls::kASmallNum<<",\"q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<"}}";
}

int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("maid_nuclear_projection CONFIG INPUT NEW_OUTPUT [model|proton|neutron|fallback::KEY=VALUE]");
 const std::string profile=argv[1];const std::set<std::string>profiles={"Default"};
 if(!profiles.count(profile))throw std::runtime_error("Unsupported named MAID density configuration");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient native overrides");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11m_00_000");run->SetEventGeneratorList("EM");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::string child=profile=="DirectAS-MAID2008"?"MAID2008":profile=="DirectAS-MAID2008LuisComparison"?"MAID2008-P33WidthScaled":"Default";
 std::map<std::string,Registry*>registries;
 if(profile=="UseRSFallback")registries["fallback"]=AlgConfigPool::Instance()->FindRegistry("genie::ReinSehgalRESPXSec","EM-NoPauliBlock");
 registries["model"]=AlgConfigPool::Instance()->FindRegistry("genie::MAIDRESPXSec",profile);
 registries["proton"]=AlgConfigPool::Instance()->FindRegistry("genie::MAIDHelicityAmplModelEMp",child);
 registries["neutron"]=AlgConfigPool::Instance()->FindRegistry("genie::MAIDHelicityAmplModelEMn",child);
 for(auto entry:registries){if(!entry.second)throw std::runtime_error("Missing named registry");entry.second->UnLock();entry.second->InhibitItemLocks();}
 const std::set<std::string>bools={"BreitWignerWeight","ApplyPiNBranchingToMAIDBW","UseMAID2PiWidth","UseMAIDEtaNWidth","EtaNApplyDamping","EtaNApplyMRoverW","UseDRJoinScheme","ApplyLuisWidthScale","ApplyLuisP33WidthScale"};
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto eq=arg.rfind('='),sep=arg.find("::");if(eq==std::string::npos||sep==std::string::npos||eq<sep)throw std::runtime_error("Explicit namespace override required");auto space=arg.substr(0,sep),key=arg.substr(sep+2,eq-sep-2);auto it=registries.find(space);if(it==registries.end())throw std::runtime_error("Unknown namespace");double value=std::stod(arg.substr(eq+1));if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");if(bools.count(key)||(key.size()>=4&&key.substr(key.size()-4)=="-Has")){if(value!=0&&value!=1)throw std::runtime_error("Boolean override");it->second->Set(key,value!=0);}else it->second->Set(key,value);}
 for(auto entry:registries){entry.second->RestoreItemLocks();entry.second->Lock();}
 const auto*model=dynamic_cast<const MAIDRESPXSec*>(AlgFactory::Instance()->GetAlgorithm("genie::MAIDRESPXSec",profile));
 if(!model||model->Id().Name()!="genie::MAIDRESPXSec"||model->Id().Config()!=profile||model->fBreitWignerMode!="MAIDW2"||model->fApplyRSNativeWCut||model->fUseRSFallbackForMissingResonances!=(profile=="UseRSFallback"))throw std::runtime_error("Outside first named density profile");
 const auto*rs=dynamic_cast<const ReinSehgalRESPXSec*>(model->fRSFallbackXSecModel);
 if(profile=="UseRSFallback"&&(!rs||rs->fUsePauliBlocking||rs->Id().Name()!="genie::ReinSehgalRESPXSec"||rs->Id().Config()!="EM-NoPauliBlock"||!rs->fNormBW||!rs->fWghtBW||!rs->fUsingDisResJoin))throw std::runtime_error("Actual fallback profile mismatch");
 if(rs&&(rs->SubAlg("HelicityAmplEMpAlg")->Id().Key()!="genie::RSHelicityAmplModelEMp/Default"||rs->SubAlg("HelicityAmplEMnAlg")->Id().Key()!="genie::RSHelicityAmplModelEMn/Default"))throw std::runtime_error("Actual fallback providers mismatch");
 const auto*hp=dynamic_cast<const MAIDHelicityAmplModelEMp*>(model->fHAmplModelEMp);const auto*hn=dynamic_cast<const MAIDHelicityAmplModelEMp*>(model->fHAmplModelEMn);
 if(!hp||!hn||hp->fUseNeutronAmplitudes||!hn->fUseNeutronAmplitudes||hp->Id().Config()!=child||hn->Id().Config()!=child)throw std::runtime_error("Actual child selection mismatch");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"tune\":\"G21_11m_00_000\",\"profile\":"<<quote(profile)<<",\"registry\":";registry(out,model->GetConfig());out<<",\"proton\":";provider(out,hp);out<<",\"neutron\":";provider(out,hn);
 out<<",\"fallback_enabled\":"<<(rs?"true":"false")<<",\"fallback_pauli\":false,\"fallback\":";if(rs)fallback(out,rs);else out<<"null";
 out<<",\"parameters\":{\"RES-EM-XSecScale\":"<<model->fXSecScaleEM<<",\"Wcut\":"<<model->fWcut<<",\"PionMass\":"<<model->fPionMass<<",\"EtaNMass\":"<<model->fEtaNMass<<"},\"options\":{\"route\":"<<quote(model->fXSecRoute)<<",\"weight_bw\":"<<(model->fWghtBW?"true":"false")<<",\"running_width\":"<<quote(model->fMAIDRunningWidthMode)<<",\"total_width\":"<<quote(model->fMAIDTotalWidthMode)<<",\"correction\":"<<quote(model->fBreitWignerConventionCorrection)<<",\"pion_numerator\":"<<(model->fApplyPiNBranchingToMAIDBW?"true":"false")<<",\"use_two_pion\":"<<(model->fUseMAID2PiWidth?"true":"false")<<",\"use_eta\":"<<(model->fUseMAIDEtaNWidth?"true":"false")<<",\"eta_damping\":"<<(model->fEtaNApplyDamping?"true":"false")<<",\"eta_mass_over_w\":"<<(model->fEtaNApplyMRoverW?"true":"false")<<",\"use_join\":"<<(model->fUseDRJoinScheme?"true":"false")<<"},\"resonances\":{";
 bool first=true;for(const auto&entry:model->fMAID2007ResParams){if(!first)out<<',';first=false;out<<quote(utils::res::AsString(entry.first))<<":{\"selected\":"<<(model->SelectedResonance(entry.first)?"true":"false")<<",\"orbital\":"<<utils::res::OrbitalAngularMom(entry.first)<<",\"parameters\":";const auto&r=entry.second;array(out,std::array<double,6>{r.mass,r.width,r.beta_pi,r.beta_2pi,r.beta_eta,r.xr});out<<'}';}
 out<<"},\"alpha\":"<<constants::kAem<<",\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"photon_test\":"<<constants::kPhotontest<<",\"small_number\":"<<controls::kASmallNum<<",\"q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<",\"resolved_xml\":{";first=true;
 for(auto name:{"CommonParam.xml","ReinSehgalRESPXSec.xml","ReinSehgalRESXSecFast.xml","RSHelicityAmplModelEMp.xml","RSHelicityAmplModelEMn.xml","MAIDRESPXSec.xml","MAIDHelicityAmplModelEMp.xml","MAIDHelicityAmplModelEMn.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int ion,hit,probe;std::string resonance;double e,w,q;unsigned count=0;
 while(in>>ion>>hit>>probe>>resonance>>e>>w>>q){
  if((hit!=2212&&hit!=2112)||(abs(probe)!=11&&abs(probe)!=13&&abs(probe)!=15))throw std::runtime_error("Unsupported process");
  const auto res=utils::res::FromString(resonance.c_str());if(res==kNoResonance||!std::isfinite(e+w+q)||e<=0||w<=0||q<0)throw std::runtime_error("Invalid row");
  const int a=(ion/10)%1000,z=(ion/10000)%1000;if(ion<1000000000||a<2||z<=0||z>=a)throw std::runtime_error("Nuclear target with both species required");
  std::unique_ptr<Interaction>state(Interaction::RESEM(ion,hit,probe,e));state->ResetBit(kIAssumeFreeNucleon);state->ExclTagPtr()->SetResonance(res);state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q);
  const auto*am=hit==2212?hp:hn;const auto&ampl=am->Compute(state.get());const auto&target=state->InitState().Tgt();double t=0,l=0;
  if(ampl.IsValid()&&q>0){if(model->fXSecRoute=="DirectAS")model->SigmaTLDirectAS(ampl,w,q,target.HitNucMass(),res,t,l);else if(res==kP33_1232)model->SigmaTLRSFBridge(ampl,w,q,target.HitNucMass(),t,l);}
  if(target.A()!=a||target.Z()!=z||target.HitNucP4().P()!=0||target.HitNucMass()!=(hit==2212?constants::kProtonMass:constants::kNeutronMass))throw std::runtime_error("Actual stationary target mismatch");
  const double value=model->XSec(state.get(),kPSWQ2fE);const double child_value=rs?rs->XSec(state.get(),kPSWQ2fE):0.;Interaction free_state(*state);free_state.SetBit(kIAssumeFreeNucleon);const double free_value=model->XSec(&free_state,kPSWQ2fE);const auto wl=state->PhaseSpace().WLim(),ql=state->PhaseSpace().Q2Lim_W();
  const double mi=state->InitState().Probe()->Mass(),ml=state->FSPrimLepton()->Mass(),mass=target.HitNucMass();
  const double ep=e-(w*w+q-mass*mass)/(2*mass),pi=std::sqrt(e*e-mi*mi),pf=std::sqrt(ep*ep-ml*ml);
  if(!(ep>ml&&e>mi))throw std::runtime_error("Noninvertible stationary projection");
  const double cosine=(2*e*ep-q-mi*mi-ml*ml)/(2*pi*pf);
  if(!std::isfinite(cosine)||std::abs(cosine)>1)throw std::runtime_error("Projection request outside physical cosine");

  out<<"{\"ion\":"<<ion<<",\"hit\":"<<hit<<",\"probe\":"<<probe<<",\"resonance\":"<<quote(resonance)<<",\"energy\":"<<e<<",\"w\":"<<w<<",\"q2\":"<<q<<",\"mass\":"<<target.HitNucMass()<<",\"lepton_mass\":"<<state->FSPrimLepton()->Mass()<<",\"actual_a\":"<<target.A()<<",\"actual_z\":"<<target.Z()<<",\"hit_momentum\":"<<target.HitNucP4().P()<<",\"hit_energy\":"<<target.HitNucP4().E()<<",\"species_count\":"<<(hit==2212?target.Z():target.N())<<",\"assume_free\":"<<(state->TestBit(kIAssumeFreeNucleon)?"true":"false")<<",\"valid_process\":"<<(model->ValidProcess(state.get())?"true":"false")<<",\"valid_kinematics\":"<<(model->ValidKinematics(state.get())?"true":"false")<<",\"provider_valid\":"<<(ampl.IsValid()?"true":"false")<<",\"value\":";number(out,value);out<<",\"assume_free_value\":";number(out,free_value);out<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<ml<<",\"eprime\":"<<ep<<",\"cosine\":"<<cosine<<",\"jacobian\":"<<utils::kinematics::Jacobian(state.get(),kPSWQ2fE,kPSTlctl)<<",\"projected_value\":";number(out,model->XSec(state.get(),kPSTlctl));out<<",\"assume_free_projected_value\":";number(out,model->XSec(&free_state,kPSTlctl));out<<",\"fallback_value\":";number(out,child_value);out<<",\"sigma_t\":";number(out,t);out<<",\"sigma_l\":";number(out,l);out<<",\"widths\":";
  array(out,std::array<double,5>{model->GammaRunning(res,w,target.HitNucMass()),model->GammaPi(res,w,target.HitNucMass()),model->Gamma2Pi(res,w,target.HitNucMass()),model->GammaEta(res,w,target.HitNucMass()),model->GammaTotal(res,w,target.HitNucMass())});out<<",\"bw\":";number(out,model->BreitWigner(res,w,target.HitNucMass()));out<<",\"w_limits\":["<<wl.min<<','<<wl.max<<"],\"q2_limits\":["<<ql.min<<','<<ql.max<<"]}\n";
  if(++count%64==0){out.flush();std::cout<<"MAID density rows "<<count<<std::endl;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");std::cout<<"MAID density completed "<<count<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
