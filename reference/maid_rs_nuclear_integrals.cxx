// Fresh stationary nuclear RS-provider MAID total; independent owning XSec rules.
// GENIE b230cbdd / GENIE Collaboration. Linked source remains read-only.
#include <array>
#include <vector>
#include <algorithm>
#include <Math/Functor.h>
#include <Math/AdaptiveIntegratorMultiDim.h>
#include "Framework/Utils/XSecSplineList.h"
#include "Framework/Conventions/Units.h"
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
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Physics/Resonance/XSection/RSHelicityAmplModelI.h"
#define protected public
#include "Physics/Resonance/XSection/MAIDHelicityAmplModelEMp.h"
#undef protected
#define private public
#include "Physics/Resonance/XSection/MAIDRESPXSec.h"
#include "Physics/Resonance/XSection/MAIDRESXSecFast.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream&out,double x){if(std::isfinite(x))out<<x;else out<<"null";}
template<class T>void array(std::ostream&out,const T&v){out<<'[';bool first=true;for(auto x:v){if(!first)out<<',';first=false;number(out,x);}out<<']';}

void provider(std::ostream&out,const MAIDHelicityAmplModelEMp*model){
 if(!model->fRSHelicityAmplModel)throw std::runtime_error("Missing nested RS provider");
 const std::string child=model->fUseNeutronAmplitudes?"genie::RSHelicityAmplModelEMn":"genie::RSHelicityAmplModelEMp";
 if(model->fRSHelicityAmplModel->Id().Name()!=child||model->fRSHelicityAmplModel->Id().Config()!="Default")throw std::runtime_error("Actual RS child mismatch");
 out<<"{\"algorithm\":"<<quote(model->Id().Name())<<",\"profile\":"<<quote(model->Id().Config())<<",\"neutron\":"<<(model->fUseNeutronAmplitudes?"true":"false")<<",\"amplitude_source\":"<<quote(model->fAmplitudeSource)<<",\"q_convention\":"<<quote(model->fRSQConvention)<<",\"registry\":";registry(out,model->GetConfig());
 out<<",\"child_algorithm\":"<<quote(child)<<",\"child_registry\":";registry(out,model->fRSHelicityAmplModel->GetConfig());
 out<<",\"parameters\":{\"DeltaMass\":"<<model->fDeltaMass<<",\"RSVectorMass\":"<<model->fRSVectorMass<<",\"RES-Omega\":"<<model->fRSOmega<<",\"RES-Zeta\":"<<model->fRSZeta<<",\"RSOriginalPhase\":"<<model->fRSOriginalPhase<<"}}";
}

// Independent Newton solve of Legendre roots; no Python/JAX quadrature input.
std::vector<std::pair<double,double>> gauss(int n){
 if(n<2||n>256)throw std::runtime_error("Rule order outside2..256");
 std::vector<std::pair<double,double>> result;
 for(int i=1;i<=n;++i){double z=std::cos(M_PI*(i-.25)/(n+.5)),der=0.;
  for(int it=0;it<100;++it){double p=1.,old=0.;for(int k=1;k<=n;++k){double v=((2*k-1)*z*p-(k-1)*old)/k;old=p;p=v;}der=n*(z*p-old)/(z*z-1);double next=z-p/der;if(std::abs(next-z)<2e-16){z=next;break;}z=next;}
  double p=1.,old=0.;for(int k=1;k<=n;++k){double v=((2*k-1)*z*p-(k-1)*old)/k;old=p;p=v;}der=n*(z*p-old)/(z*z-1);
  result.push_back({(z+1)/2,1/((1-z*z)*der*der)});
 }return result;
}

int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("maid_rs_nuclear_integrals CONFIG INPUT NEW_OUTPUT [model|proton|neutron::KEY=VALUE]");
 const std::string profile=argv[1];const std::set<std::string>profiles={"DirectAS-RSOriginal","DirectAS-RSOriginalP33","RSOriginalP33","RSOriginalP33-QStar"};
 if(!profiles.count(profile))throw std::runtime_error("Unsupported named MAID density configuration");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient native overrides");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11m_00_000");run->SetEventGeneratorList("EM");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::string child=profile=="DirectAS-RSOriginal"?"RSOriginal":profile=="RSOriginalP33-QStar"?"RSOriginalP33-QStar":"RSOriginalP33";
 std::map<std::string,Registry*>registries;
 registries["model"]=AlgConfigPool::Instance()->FindRegistry("genie::MAIDRESPXSec",profile);
 registries["proton"]=AlgConfigPool::Instance()->FindRegistry("genie::MAIDHelicityAmplModelEMp",child);
 registries["neutron"]=AlgConfigPool::Instance()->FindRegistry("genie::MAIDHelicityAmplModelEMn",child);
 for(auto entry:registries){if(!entry.second)throw std::runtime_error("Missing named registry");entry.second->UnLock();entry.second->InhibitItemLocks();}
 const std::set<std::string>bools={"BreitWignerWeight","ApplyPiNBranchingToMAIDBW","UseMAID2PiWidth","UseMAIDEtaNWidth","EtaNApplyDamping","EtaNApplyMRoverW","UseDRJoinScheme","ApplyLuisWidthScale","ApplyLuisP33WidthScale"};
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto eq=arg.rfind('='),sep=arg.find("::");if(eq==std::string::npos||sep==std::string::npos||eq<sep)throw std::runtime_error("Explicit namespace override required");auto space=arg.substr(0,sep),key=arg.substr(sep+2,eq-sep-2);auto it=registries.find(space);if(it==registries.end())throw std::runtime_error("Unknown namespace");double value=std::stod(arg.substr(eq+1));if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");if(bools.count(key)||(key.size()>=4&&key.substr(key.size()-4)=="-Has")){if(value!=0&&value!=1)throw std::runtime_error("Boolean override");it->second->Set(key,value!=0);}else it->second->Set(key,value);}
 for(auto entry:registries){entry.second->RestoreItemLocks();entry.second->Lock();}
 const auto*model=dynamic_cast<const MAIDRESPXSec*>(AlgFactory::Instance()->GetAlgorithm("genie::MAIDRESPXSec",profile));
 if(!model||model->Id().Name()!="genie::MAIDRESPXSec"||model->Id().Config()!=profile||model->fBreitWignerMode!="MAIDW2"||model->fApplyRSNativeWCut||model->fUseRSFallbackForMissingResonances)throw std::runtime_error("Outside first named density profile");
 const auto*integrator=dynamic_cast<const MAIDRESXSecFast*>(model->fXSecIntegrator);
 if(!integrator||integrator->Id().Name()!="genie::MAIDRESXSecFast"||run->BareXSecPreCalc()||!XSecSplineList::Instance()->IsEmpty()||(model->GetConfig().Exists("BreitWignerNorm")&&model->GetConfig().GetBool("BreitWignerNorm"))||!model->fWghtBW||!model->fUseDRJoinScheme||model->fMAIDTotalWidthMode!="PionOnly")throw std::runtime_error("Outside fresh regular total contract");
 const auto*hp=dynamic_cast<const MAIDHelicityAmplModelEMp*>(model->fHAmplModelEMp);const auto*hn=dynamic_cast<const MAIDHelicityAmplModelEMp*>(model->fHAmplModelEMn);
 if(!hp||!hn||hp->Id().Name()!="genie::MAIDHelicityAmplModelEMp"||hn->Id().Name()!="genie::MAIDHelicityAmplModelEMn"||hp->fUseNeutronAmplitudes||!hn->fUseNeutronAmplitudes||hp->Id().Config()!=child||hn->Id().Config()!=child)throw std::runtime_error("Actual child selection mismatch");
 for(auto h:{hp,hn})if(h->fAmplitudeSource!=(child=="RSOriginal"?"RSOriginal":"RSOriginalP33")||h->fRSQConvention!=(child=="RSOriginalP33-QStar"?"QStar":"RSLab"))throw std::runtime_error("Actual RS source/convention mismatch");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"tune\":\"G21_11m_00_000\",\"profile\":"<<quote(profile)<<",\"registry\":";registry(out,model->GetConfig());out<<",\"integrator_registry\":";registry(out,integrator->GetConfig());out<<",\"bare_precalc\":false,\"spline_list_empty\":true,\"breit_wigner_norm\":false,\"proton\":";provider(out,hp);out<<",\"neutron\":";provider(out,hn);
 out<<",\"parameters\":{\"RES-EM-XSecScale\":"<<model->fXSecScaleEM<<",\"Wcut\":"<<model->fWcut<<",\"PionMass\":"<<model->fPionMass<<",\"EtaNMass\":"<<model->fEtaNMass<<"},\"options\":{\"route\":"<<quote(model->fXSecRoute)<<",\"weight_bw\":"<<(model->fWghtBW?"true":"false")<<",\"running_width\":"<<quote(model->fMAIDRunningWidthMode)<<",\"total_width\":"<<quote(model->fMAIDTotalWidthMode)<<",\"correction\":"<<quote(model->fBreitWignerConventionCorrection)<<",\"pion_numerator\":"<<(model->fApplyPiNBranchingToMAIDBW?"true":"false")<<",\"use_two_pion\":"<<(model->fUseMAID2PiWidth?"true":"false")<<",\"use_eta\":"<<(model->fUseMAIDEtaNWidth?"true":"false")<<",\"eta_damping\":"<<(model->fEtaNApplyDamping?"true":"false")<<",\"eta_mass_over_w\":"<<(model->fEtaNApplyMRoverW?"true":"false")<<",\"use_join\":"<<(model->fUseDRJoinScheme?"true":"false")<<"},\"resonances\":{";
 bool first=true;for(const auto&entry:model->fMAID2007ResParams){if(!first)out<<',';first=false;out<<quote(utils::res::AsString(entry.first))<<":{\"selected\":"<<(model->SelectedResonance(entry.first)?"true":"false")<<",\"pole_mass\":"<<utils::res::Mass(entry.first)<<",\"orbital\":"<<utils::res::OrbitalAngularMom(entry.first)<<",\"parameters\":";const auto&r=entry.second;array(out,std::array<double,6>{r.mass,r.width,r.beta_pi,r.beta_2pi,r.beta_eta,r.xr});out<<'}';}
 out<<"},\"alpha\":"<<constants::kAem<<",\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"photon_test\":"<<constants::kPhotontest<<",\"small_number\":"<<controls::kASmallNum<<",\"q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<",\"resolved_xml\":{";first=true;
 for(auto name:{"CommonParam.xml","MAIDRESPXSec.xml","MAIDHelicityAmplModelEMp.xml","MAIDHelicityAmplModelEMn.xml","MAIDRESXSecFast.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int ion,hit,probe,mode;std::string resonance;double e,arg1,arg2;unsigned count=0;
 while(in>>ion>>hit>>probe>>resonance>>e>>mode>>arg1>>arg2){
  if((hit!=2212&&hit!=2112)||(abs(probe)!=11&&abs(probe)!=13&&abs(probe)!=15)||mode<0||mode>1)throw std::runtime_error("Unsupported process/rule");
  const auto res=utils::res::FromString(resonance.c_str());if(res==kNoResonance||!std::isfinite(e+arg1+arg2)||e<=0)throw std::runtime_error("Invalid row");
  const int a=(ion/10)%1000,z=(ion/10000)%1000;if(ion<1000000000||a<2||z<=0||z>=a)throw std::runtime_error("Explicit nuclear target with both species required");
  std::unique_ptr<Interaction>state(Interaction::RESEM(ion,hit,probe,e));state->ResetBit(kIAssumeFreeNucleon);state->ExclTagPtr()->SetResonance(res);
  const auto&target=state->InitState().Tgt();const double mass=target.HitNucMass(),ml=state->FSPrimLepton()->Mass();const auto wl=state->PhaseSpace().WLim();
  if(target.A()!=a||target.Z()!=z||target.HitNucP4().P()!=0||target.HitNucP4().E()!=mass||mass!=(hit==2212?constants::kProtonMass:constants::kNeutronMass))throw std::runtime_error("Actual stationary physical target mismatch");
  const int species=hit==2212?target.Z():target.N();
  const double low=mass+model->fPionMass,high=model->fWcut,qcut=KPhaseSpace::GetQ2MinEM();
  auto rp=model->fMAID2007ResParams.find(res);if(rp==model->fMAID2007ResParams.end())throw std::runtime_error("Missing actual resonance controls");
  bool nonempty=high>low;
  if(!(std::abs(mass-model->fPionMass)<=wl.min))throw std::runtime_error("Pion pseudothreshold overlaps native W support");
  if(nonempty){state->KinePtr()->SetW(high);const auto ql=state->PhaseSpace().Q2Lim_W();const double hand=2*e*(2*mass*e-high*high+mass*mass)/(mass+2*e);
   if(!(low>wl.min&&high<wl.max&&rp->second.mass>low&&state->PhaseSpace().IsAboveThreshold()&&ql.min==qcut&&std::min(ql.max,hand)>qcut))throw std::runtime_error("Outside sufficient regular total support");}
  unsigned long long calls=0,negative=0;double error=0.;long double total=0.;int status=0,neval=0;
  auto density=[&](double w,double q){state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q);++calls;double value=model->XSec(state.get(),kPSWQ2fE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native ordinate");Interaction free_state(*state);free_state.SetBit(kIAssumeFreeNucleon);const double free_value=model->XSec(&free_state,kPSWQ2fE);if(!std::isfinite(free_value)||value!=species*free_value)throw std::runtime_error("Native normal/assume-free species bridge failed");if(value<0)++negative;return value;};
  if(nonempty){
   if(mode==0){
    if(arg1!=int(arg1)||arg2!=int(arg2))throw std::runtime_error("Integer Gaussian orders required");auto wrule=gauss(int(arg1)),qrule=gauss(int(arg2));
    std::vector<double>edges={low,high};for(double n:{-4.,-2.,-1.,0.,1.,2.,4.}){double w=rp->second.mass+n*rp->second.width;if(w>low&&w<high)edges.push_back(w);}std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
    for(size_t j=1;j<edges.size();++j){const double lo=edges[j-1],width=edges[j]-lo;
     for(auto wn:wrule){const double w=lo+width*wn.first*wn.first;state->KinePtr()->SetW(w);const auto ql=state->PhaseSpace().Q2Lim_W();const double hand=2*e*(2*mass*e-w*w+mass*mass)/(mass+2*e),qh=std::min(ql.max,hand),logwidth=std::log(qh/qcut);
      if(ql.min!=qcut||!(qh>qcut))throw std::runtime_error("Regular support failed inside rule");
      for(auto qn:qrule){double q=qcut*std::exp(logwidth*qn.first);total+=(long double)density(w,q)*2*width*wn.first*wn.second*q*logwidth*qn.second;}
     }
    }
   }else if(mode==1){
    if(!(arg1>0)||arg2<1000||arg2!=int(arg2))throw std::runtime_error("Positive tolerance/integer cap required");
    // Independent owning-geometry adaptive rule: no Gaussian W panels, no
    // pion-threshold trim, no logarithmic Q map, no Hand support contraction.
    const double scale=1e-38*units::cm2,wlo=wl.min,whi=std::min(wl.max,model->fWcut);
    ROOT::Math::Functor fn([&](const double*x){const double w=wlo+(whi-wlo)*x[0];state->KinePtr()->SetW(w);const auto ql=state->PhaseSpace().Q2Lim_W();if(ql.min<0||ql.max<ql.min)return 0.;return density(w,ql.min+(ql.max-ql.min)*x[1])*(whi-wlo)*(ql.max-ql.min)/scale;},2);
    ROOT::Math::AdaptiveIntegratorMultiDim ig(fn,0.,arg1,int(arg2));double lower[2]={0.,0.},upper[2]={1.,1.};total=ig.Integral(lower,upper)*scale;error=ig.Error()*scale;status=ig.Status();neval=ig.NEval();
    if(neval>=int(arg2)||error>arg1*std::abs((double)total))status=std::max(status,4);
   }
  }
  out<<"{\"ion\":"<<ion<<",\"species_count\":"<<species<<",\"hit_momentum\":"<<target.HitNucP4().P()<<",\"hit_energy\":"<<target.HitNucP4().E()<<",\"hit\":"<<hit<<",\"probe\":"<<probe<<",\"resonance\":"<<quote(resonance)<<",\"energy\":"<<e<<",\"mode\":"<<mode<<",\"arg1\":"<<arg1<<",\"arg2\":"<<arg2<<",\"mass\":"<<mass<<",\"lepton_mass\":"<<ml<<",\"actual_a\":"<<target.A()<<",\"actual_z\":"<<target.Z()<<",\"assume_free\":false,\"value\":";number(out,(double)total);
  out<<",\"error\":";if(mode==1)number(out,error);else out<<"null";out<<",\"status\":";if(mode==2)out<<"null";else out<<status;
  out<<",\"evaluations\":"<<neval<<",\"native_xsec_calls\":"<<2*calls<<",\"normal_calls\":"<<calls<<",\"assume_free_bridge_calls\":"<<calls<<",\"negative_native_samples\":"<<negative<<",\"w_limits\":["<<wl.min<<','<<wl.max<<"],\"regular_w_limits\":["<<low<<','<<high<<"],\"q2_floor\":"<<qcut<<",\"measure\":\"dW_dQ2_GeV^-2_per_nucleus\",\"numerical_profile\":"<<quote(mode==0?"native_XSec_independent_Gauss_regular_total":mode==1?"native_XSec_owning_geometry_adaptive":"literal_owning_Integral_diagnostic")<<"}\n";
  out.flush();std::cout<<"MAID fresh total checkpoint "<<++count<<" native calls "<<calls<<" status "<<status<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
