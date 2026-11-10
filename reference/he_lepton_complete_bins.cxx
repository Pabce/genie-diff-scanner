// Independent nested adaptive finite n1/n2 box projection of native GLRES/HENuEl.
#include <cmath>
#include <fstream>
#include <iostream>
#include <TLorentzVector.h>
#include <algorithm>
#include <vector>
#include <Math/Integrator.h>
#include <Math/Functor.h>
#include "Physics/HELepton/XSection/Born.h"
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/ParticleData/PDGUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: he_lepton_complete_bins MODEL INPUT OUTPUT [Xsec-Wmin=VALUE]");
 std::string model=argv[1];if(model!="GLRESPXSec"&&model!="HENuElPXSec")throw std::runtime_error("Explicit model required");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("GHE19_00b_00_000");run->SetEventGeneratorList("HEDIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=genie::AlgConfigPool::Instance()->FindRegistry("genie::"+model,"Default");if(!reg)throw std::runtime_error("Missing native registry");
 for(int i=4;i<argc;++i){std::string token=argv[i];auto eq=token.find('=');if(eq==std::string::npos||model!="GLRESPXSec"||token.substr(0,eq)!="Xsec-Wmin")throw std::runtime_error("Unsupported override");double v=std::stod(token.substr(eq+1));if(!std::isfinite(v)||v<0)throw std::runtime_error("Invalid Wmin");reg->UnLock();reg->InhibitItemLocks();reg->Set("Xsec-Wmin",v);reg->RestoreItemLocks();reg->Lock();}
 auto*alg=genie::AlgFactory::Instance()->GetAlgorithm("genie::"+model,"Default");auto*xs=dynamic_cast<const genie::XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Native factory unavailable");
 std::ifstream input(argv[2]);std::ofstream out(argv[3]);if(!input||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"constants\":["<<genie::constants::kGF<<','<<genie::constants::kMw<<','<<genie::constants::kMz<<','<<genie::PDGLibrary::Instance()->Find(-24)->Width()<<','<<genie::PDGLibrary::Instance()->Find(23)->Width()<<"],\"electron_mass\":"<<genie::constants::kElectronMass<<",\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","GLRESPXSec.xml","HENuElPXSec.xml","HELeptonXSec.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(genie::utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif

 out<<"]}\n";int target,probe,current,final,free,cap,logpanels;double energy,lower_n1,upper_n1,lower_n2,upper_n2,outer_tolerance,inner_tolerance;size_t count=0;
 genie::Born born;
 while(input>>target>>probe>>current>>final>>energy>>lower_n1>>upper_n1>>lower_n2>>upper_n2>>free>>outer_tolerance>>inner_tolerance>>cap>>logpanels){
  if((current<1||current>5)||!std::isfinite(energy)||energy<=0||!std::isfinite(lower_n1)||!std::isfinite(upper_n1)||lower_n1< -1||upper_n1>1||upper_n1<lower_n1||!std::isfinite(lower_n2)||!std::isfinite(upper_n2)||lower_n2<0||upper_n2>1||upper_n2<lower_n2||(free!=0&&free!=1)||!std::isfinite(outer_tolerance)||outer_tolerance<=0||!std::isfinite(inner_tolerance)||inner_tolerance<=0||cap<100||logpanels<1||logpanels>128)throw std::runtime_error("Invalid outer integration row");
  genie::InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(0);const genie::InteractionType_t currents[]={genie::kIntNull,genie::kIntWeakCC,genie::kIntWeakNC,
      genie::kIntEM,genie::kIntWeakMix,genie::kIntDarkMatter};
  genie::ProcessInfo proc(genie::kScGlashowResonance,currents[current]);genie::Interaction state(init,proc);state.ExclTagPtr()->SetFinalLepton(final);if(free)state.SetBit(genie::kIAssumeFreeElectron);
  const double mi=genie::constants::kElectronMass,mo=state.FSPrimLepton()->Mass();
  int total_evaluations=0,inner_calls=0,inner_status=0,outer_status=0;double max_inner_scaled_error=0;
  auto inner_at=[&](double n1){
   if(!std::isfinite(n1)||n1<lower_n1||n1>upper_n1)throw std::runtime_error("Native outer node outside n1 interval");
   state.KinePtr()->SetKV(genie::kKVn1,n1);const double nlo=lower_n2,nhi=upper_n2;
  const double s=born.GetS(mi,energy),t=born.GetT(mi,mo,s,n1);
  if(!std::isfinite(s)||!std::isfinite(t))throw std::runtime_error("Nonfinite derived invariant");
  double value=0,error=0,lo=nlo,hi=nlo,zeta=0;int evaluations=0,status=0,panels=0;
  if(t==0)return 0.;
  if(t<0){
   zeta=born.GetReAlpha()/genie::constants::kPi*(2*std::log(std::sqrt(-t)/mi)-1);
   if(!std::isfinite(zeta))throw std::runtime_error("Nonfinite derived radiator exponent");
   if(zeta==0)return 0.;
   if(zeta>0){
    // Direct inversion of Born::IsInPhaseSpace, independently of pure quadrature.
    const double lower=mi/(mi+2*energy)+(mo*mo-mi*mi)/2/energy/(mi+2*energy);
    const double upper=1-(mo*mo-mi*mi)/2/energy/mi;
    const double a=(mi*mi-t)/(2*mi),b=t/(2*mi);
    auto clamp=[](double x){return std::max(0.,std::min(1.,x));};
    double vlo=clamp((energy*upper-a)/b),vhi=clamp((energy*lower-a)/b);
    if(model=="GLRESPXSec"&&genie::pdg::IsPion(final)){double wmin=alg->GetConfig().GetDouble("Xsec-Wmin");vhi=std::min(vhi,clamp(1-wmin*wmin/s));}
    lo=std::max(nlo,std::pow(vlo,zeta));hi=std::min(nhi,std::pow(vhi,zeta));
    if(lower>upper||hi<lo)hi=lo;
    std::vector<double>edges={lo,hi};
    if(model=="GLRESPXSec"){
     const double mw=genie::constants::kMw,gw=genie::PDGLibrary::Instance()->Find(-24)->Width();
     // Different pole partitions from the fixed-rule pure implementation.
     for(double k:{-32.,-8.,-2.,0.,2.,8.,32.})edges.push_back(std::max(lo,std::min(hi,std::pow(clamp(1-(mw*mw+k*mw*gw)/s),zeta))));
    }
    if(model=="HENuElPXSec"&&current==1&&probe!=12){
      for(double invariant:{mi*mi,mo*mo})edges.push_back(std::max(lo,std::min(hi,std::pow(clamp(1-invariant/s),zeta))));
    }
    std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
    for(size_t j=1;j<edges.size();++j)if(edges[j]>edges[j-1]){
     ROOT::Math::Functor1D fun([&](double node){if(++evaluations>cap||++total_evaluations>cap)throw std::runtime_error("Explicit adaptive evaluation cap exceeded");state.KinePtr()->SetKV(genie::kKVn2,node);double v=xs->XSec(&state,genie::kPSn1n2fE);if(!std::isfinite(v))throw std::runtime_error("Nonfinite native density");double scaled=v*1e12;if(!std::isfinite(scaled))throw std::runtime_error("Nonfinite scaled native density");return scaled;});
     ROOT::Math::Integrator ig(fun,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,inner_tolerance,10000);
     double result=ig.Integral(edges[j-1],edges[j]),estimate=ig.Error();if(!std::isfinite(result)||!std::isfinite(estimate)||estimate<0)throw std::runtime_error("Nonfinite native inner result");value+=result/1e12;error+=estimate/1e12;status=std::max(status,ig.Status());++panels;
    }
   }
  }

   if(!std::isfinite(value)||!std::isfinite(error)||error<0)throw std::runtime_error("Nonfinite accumulated inner integral");
   inner_status=std::max(inner_status,status);if(value!=0)max_inner_scaled_error=std::max(max_inner_scaled_error,error/std::abs(value));
   if(++inner_calls%1000==0)std::cout<<"HE nested adaptive inner calls "<<inner_calls<<" native densities "<<total_evaluations<<'\n'<<std::flush;
   return value;
  };
  const double ss=born.GetS(mi,energy),a=born.GetT(mi,mo,ss,0.),slope=(ss-mi*mi)*(ss-mo*mo)/(2*ss);
  if(!std::isfinite(ss)||!std::isfinite(a)||!std::isfinite(slope))throw std::runtime_error("Invalid outer invariants");
  const double q_lower_n=-(a+slope*lower_n1),q_upper_n=-(a+slope*upper_n1),qmin=std::max(q_upper_n,std::exp(1.)*mi*mi),qmax=q_lower_n;
  double value=0,error=0;
  if(energy>std::max(0.,(mo*mo-mi*mi)/(2*mi))&&slope>0&&qmax>qmin){
   const double lo=std::log(qmin),hi=std::log(qmax);
   ROOT::Math::Functor1D fun([&](double u){double q=std::exp(u);double n1=q>(q_lower_n+q_upper_n)/2?lower_n1+(q_lower_n-q)/slope:upper_n1-(q-q_upper_n)/slope;double v=inner_at(n1)*q/slope*1e12;if(!std::isfinite(v))throw std::runtime_error("Nonfinite outer integrand");return v;});
   for(int panel=0;panel<logpanels;++panel){
    ROOT::Math::Integrator ig(fun,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,outer_tolerance,10000);double result=ig.Integral(lo+(hi-lo)*panel/logpanels,lo+(hi-lo)*(panel+1)/logpanels),estimate=ig.Error();if(!std::isfinite(result)||!std::isfinite(estimate)||estimate<0)throw std::runtime_error("Invalid outer adaptive result");value+=result/1e12;error+=estimate/1e12;outer_status=std::max(outer_status,ig.Status());
   }
  }
  if(!std::isfinite(value)||!std::isfinite(error)||error<0)throw std::runtime_error("Invalid accumulated outer result");
  out<<"{\"value\":"<<value<<",\"estimated_outer_error\":"<<error<<",\"max_inner_scaled_error\":"<<max_inner_scaled_error<<",\"outer_status\":"<<outer_status<<",\"inner_status\":"<<inner_status<<",\"inner_calls\":"<<inner_calls<<",\"evaluations\":"<<total_evaluations<<",\"q_lower\":"<<qmin<<",\"q_upper\":"<<qmax<<",\"outgoing_mass\":"<<mo<<",\"Z\":"<<state.InitState().Tgt().Z()<<",\"N\":"<<state.InitState().Tgt().N()<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<"}\n";
  out.flush();std::cout<<"HELepton outer adaptive progress "<<++count<<" native evaluations "<<total_evaluations<<'\n'<<std::flush;
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete IO");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
