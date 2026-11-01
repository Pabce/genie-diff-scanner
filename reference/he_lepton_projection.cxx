// Independent adaptive n2 projection of ordinary native GLRES/HENuEl densities.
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
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: he_lepton_projection MODEL INPUT OUTPUT [Xsec-Wmin=VALUE]");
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
 out<<"]}\n";int target,probe,current,final,free,cap;double energy,n1,nlo,nhi,tolerance;size_t count=0;
 genie::Born born;
 while(input>>target>>probe>>current>>final>>energy>>n1>>nlo>>nhi>>free>>tolerance>>cap){
  if(current!=1&&current!=2)throw std::runtime_error("Explicit weak current required");
  if(!std::isfinite(energy)||energy<=0||!std::isfinite(n1)||std::abs(n1)>1||!std::isfinite(nlo)||!std::isfinite(nhi)||nlo<0||nhi>1||nhi<nlo||!std::isfinite(tolerance)||tolerance<=0||cap<100)throw std::runtime_error("Invalid projection controls");
  genie::InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(0);genie::ProcessInfo proc(genie::kScGlashowResonance,current==1?genie::kIntWeakCC:genie::kIntWeakNC);genie::Interaction state(init,proc);state.ExclTagPtr()->SetFinalLepton(final);state.KinePtr()->SetKV(genie::kKVn1,n1);if(free)state.SetBit(genie::kIAssumeFreeElectron);
  const double mi=genie::constants::kElectronMass,mo=state.FSPrimLepton()->Mass();
  const double s=born.GetS(mi,energy),t=born.GetT(mi,mo,s,n1);
  if(!std::isfinite(s)||!std::isfinite(t))throw std::runtime_error("Nonfinite derived invariant");
  double value=0,error=0,lo=nlo,hi=nlo,zeta=0;int evaluations=0,status=0,panels=0;
  if(t==0)throw std::runtime_error("Zero-transfer radiator is an unsupported endpoint");
  if(t<0){
   zeta=born.GetReAlpha()/genie::constants::kPi*(2*std::log(std::sqrt(-t)/mi)-1);
   if(!std::isfinite(zeta))throw std::runtime_error("Nonfinite derived radiator exponent");
   if(zeta==0)throw std::runtime_error("Zero radiator exponent is unsupported");
   if(zeta>0){
    // Direct inversion of Born::IsInPhaseSpace, independently of pure quadrature.
    const double lower=mi/(mi+2*energy)+(mo*mo-mi*mi)/2/energy/(mi+2*energy);
    const double upper=1-(mo*mo-mi*mi)/2/energy/mi;
    const double a=(mi*mi-t)/(2*mi),b=t/(2*mi);
    auto clamp=[](double x){return std::max(0.,std::min(1.,x));};
    double vlo=clamp((energy*upper-a)/b),vhi=clamp((energy*lower-a)/b);
    if(final==211){double wmin=alg->GetConfig().GetDouble("Xsec-Wmin");vhi=std::min(vhi,clamp(1-wmin*wmin/s));}
    lo=std::max(nlo,std::pow(vlo,zeta));hi=std::min(nhi,std::pow(vhi,zeta));
    if(lower>upper||hi<lo)hi=lo;
    std::vector<double>edges={lo,hi};
    if(model=="GLRESPXSec"){
     const double mw=genie::constants::kMw,gw=genie::PDGLibrary::Instance()->Find(-24)->Width();
     // Different pole partitions from the fixed-rule pure implementation.
     for(double k:{-32.,-8.,-2.,0.,2.,8.,32.})edges.push_back(std::max(lo,std::min(hi,std::pow(clamp(1-(mw*mw+k*mw*gw)/s),zeta))));
    }
    std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
    for(size_t j=1;j<edges.size();++j)if(edges[j]>edges[j-1]){
     ROOT::Math::Functor1D fun([&](double node){if(++evaluations>cap)throw std::runtime_error("Explicit adaptive evaluation cap exceeded");state.KinePtr()->SetKV(genie::kKVn2,node);double v=xs->XSec(&state,genie::kPSn1n2fE);if(!std::isfinite(v))throw std::runtime_error("Nonfinite native density");return v*1e12;});
     ROOT::Math::Integrator ig(fun,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,tolerance,10000);
     value+=ig.Integral(edges[j-1],edges[j])/1e12;error+=ig.Error()/1e12;status=std::max(status,ig.Status());++panels;
    }
   }
  }
  out<<"{\"value\":"<<value<<",\"estimated_error\":"<<error<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"panels\":"<<panels<<",\"lower\":"<<lo<<",\"upper\":"<<hi<<",\"zeta\":"<<zeta<<",\"outgoing_mass\":"<<mo<<",\"Z\":"<<state.InitState().Tgt().Z()<<",\"N\":"<<state.InitState().Tgt().N()<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<"}\n";
  out.flush();std::cout<<"HELepton adaptive progress "<<++count<<" evaluations "<<evaluations<<" status "<<status<<'\n'<<std::flush;
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"HELepton native complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
