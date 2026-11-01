// Direct Berger-Sehgal 2015 coherent-pion oracle. GENIE source is read-only.
#include <cmath>
#include <fstream>
#include <memory>
#include <set>
#include <algorithm>
#include <vector>
#include <Math/Functor.h>
#include <Math/AdaptiveIntegratorMultiDim.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Utils/HadXSUtils.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream&o,double x){if(std::isfinite(x))o<<x;else o<<"null";}
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="BergerSehgalFM"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_bs_fm_integrals BergerSehgalFM INPUT NEW_OUTPUT [consumer::KEY=VALUE]");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find("::"),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+2,eq-c-2),v=s.substr(eq+1);Registry*r=nullptr;
  if(consumer=="model"&&std::set<std::string>{"COH-Ma","COH-Ro","CabibboAngle","COH-UseRSPionXSec"}.count(key))r=pool->FindRegistry("genie::BergerSehgalFMCOHPiPXSec2015","Default");
  else if(consumer=="integrator"&&std::set<std::string>{"gsl-integration-type","gsl-relative-tolerance","gsl-max-eval","gsl-min-eval","COH-Q2-min","COH-Q2-max","COH-t-max"}.count(key))r=pool->FindRegistry("genie::COHXSec","Default");
  else throw std::runtime_error("Unsupported override");
  r->UnLock();r->InhibitItemLocks();
  if(key=="gsl-integration-type")r->Set(key,v);
  else if(key=="COH-UseRSPionXSec"){if(v!="0"&&v!="1")throw std::runtime_error("Boolean must be 0/1");r->Set(key,v=="1");}
  else if(key=="gsl-max-eval"||key=="gsl-min-eval")r->Set(key,std::stoi(v));
  else{double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");r->Set(key,value);}
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::BergerSehgalFMCOHPiPXSec2015","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing BergerSehgalFM model");
 auto*integrator=alg->SubAlg("XSec-Integrator");if(integrator->Id().Name()!="genie::COHXSec")throw std::runtime_error("Unexpected integrator");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,integrator->GetConfig());
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"proton_mass\":"<<constants::kProtonMass<<",\"nucleon_mass\":"<<constants::kNucleonMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"fermi\":"<<units::fermi<<",\"millibarn\":"<<units::mb<<",\"epsilon\":"<<controls::kASmallNum<<"},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","BergerSehgalFMCOHPiPXSec2015.xml","COHXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";

 int target,probe,cc,mode;double energy,tolerance,requested_cap;size_t count=0;
 while(in>>target>>probe>>cc>>energy>>tolerance>>requested_cap>>mode){
  if(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)throw std::runtime_error("Neutrino probe required");
  if((cc!=0&&cc!=1)||mode!=3||!(tolerance>0)||requested_cap<1000||requested_cap>1e8)throw std::runtime_error("CC0/1; mode3; positive tolerance and bounded evaluation cap required");
  int pion=cc?(probe>0?211:-211):111;
  std::unique_ptr<Interaction>s(cc?Interaction::COHCC(target,probe,pion,energy):Interaction::COHNC(target,probe,pion,energy));s->SetBit(kISkipProcessChk);
  const auto&phase=s->PhaseSpace();auto yl=phase.YLim();
  double mass=s->InitState().Tgt().Mass(),ml=s->FSPrimLepton()->Mass(),mpi=cc?constants::kPionMass:constants::kPi0Mass,eps=controls::kASmallNum;
  double qcap=integrator->GetConfig().GetDouble("COH-Q2-max"),tcap=integrator->GetConfig().GetDouble("COH-t-max"),scale=1e-38*units::cm2;
  bool rs=alg->GetConfig().GetBool("COH-UseRSPionXSec");
  if(!(mass>mpi/2&&tcap>eps&&tcap<2*mass*mass&&qcap>eps))throw std::runtime_error("Outside declared bounded-t coherent profile");
  double low=energy*yl.min,high=energy*yl.max;
  auto clipped=[](std::vector<double> values,double lo,double hi){for(auto&v:values)v=std::clamp(v,lo,hi);std::sort(values.begin(),values.end());values.erase(std::unique(values.begin(),values.end()),values.end());return values;};
  std::vector<double>responses={mpi,-mpi};for(double p:{1.9,1.2,1.9,1.5}){responses.push_back(std::hypot(mpi,p));responses.push_back(-std::hypot(mpi,p));}
  if(!rs)for(double p:{0.,.076,.080,.100,.148,.162,.226,.486,.584,.662,.766,.870,1.})responses.push_back(mpi+p);
  std::vector<double>tcuts={eps,tcap};for(double p:responses){tcuts.push_back(2*mass*(low-p));tcuts.push_back(2*mass*(high-p));}
  for(int i=1;i<8;++i)tcuts.push_back(std::exp(std::log(eps)+(std::log(tcap)-std::log(eps))*i/8.));tcuts=clipped(tcuts,eps,tcap);
  std::vector<double>a={0.,2*mass*eps,0.,2*mass*(1-eps),2*mass,-4*energy},b={eps,0.,qcap,0.,-2*mass*mpi-mpi*mpi,4*energy*energy};
  auto add_roots=[](std::vector<double>&v,double aa,double bb,double c){double disc=bb*bb-4*aa*c;if(aa!=0&&disc>0){double radical=std::sqrt(disc),q=-.5*(bb+(bb>=0?radical:-radical));v.push_back(q/aa);if(q!=0)v.push_back(c/q);}else if(aa==0&&bb!=0)v.push_back(-c/bb);};
  auto ncuts=[&](double t){
   double recoil=t/(2*mass),r2=recoil*recoil+t,center=t-mpi*mpi;std::vector<double>v={low,high};
   for(double p:responses)v.push_back(recoil+p);
   for(size_t i=0;i<a.size();++i){for(size_t j=i+1;j<a.size();++j)if(a[i]!=a[j])v.push_back((b[j]-b[i])/(a[i]-a[j]));
    if(cc)add_roots(v,a[i],b[i]+ml*ml-a[i]*energy,-b[i]*energy);
    for(double sign:{-1.,1.}){double d=b[i]-center;
     add_roots(v,-t-sign*recoil*a[i]+.25*a[i]*a[i],2*t*recoil-sign*recoil*(d-a[i]*recoil)+.5*a[i]*d,-t*recoil*recoil+sign*recoil*recoil*d+.25*d*d+r2*mpi*mpi);
     double den=a[i]-sign*2*recoil;if(den!=0)v.push_back(-(d+sign*2*recoil*recoil)/den);
    }
   }
   if(high>low&&low>0)for(int i=1;i<4;++i)v.push_back(std::exp(std::log(low)+(std::log(high)-std::log(low))*i/4.));
   return clipped(v,low,high);
  };
  unsigned long long calls=0,negative=0;int status=0,evaluations=0;double value=0,error=0;
  auto density=[&](double nu,double q,double t){s->KinePtr()->SetQ2(q);s->KinePtr()->Sety(nu/energy);s->KinePtr()->Sett(t);utils::kinematics::UpdateXFromQ2Y(s.get());++calls;double v=xs->XSec(s.get(),kPSQ2yfE);if(!std::isfinite(v))throw std::runtime_error("Nonfinite native FM density");if(v<0)++negative;return v;};
  out<<"{\"profile\":\"native_FM_Q2yt_bounded_support_adaptive\",\"panels\":[";bool first=true;
  if(phase.IsAboveThreshold()&&high>low){
   unsigned panelcap=std::max(1000,int(requested_cap)/int(tcuts.size()-1));
   for(size_t i=1;i<tcuts.size();++i){
    ROOT::Math::Functor fn([&](const double*z){
     double t=std::exp(z[0]),sum=0;auto cuts=ncuts(t);double recoil=t/(2*mass),r2=recoil*recoil+t,center=t-mpi*mpi;
     for(size_t j=1;j<cuts.size();++j){double width=cuts[j]-cuts[j-1],nu=cuts[j-1]+width*z[1],epi=nu-recoil;
      double momentum=std::sqrt(std::max(0.,epi*epi-mpi*mpi)),band=2*std::abs(recoil*epi-momentum*std::sqrt(r2));
      double qlo=std::max({eps,2*mass*eps*nu,center-band});if(cc)qlo=std::max(qlo,ml*ml*nu/(energy-nu));
      double qhi=std::min({qcap,2*mass*(1-eps)*nu,2*mass*(nu-mpi)-mpi*mpi,4*energy*(energy-nu),center+band});
      if(!(qhi>qlo&&band>0))continue;
      double logspan=std::log(qhi)-std::log(qlo),q=std::exp(std::log(qlo)+logspan*z[2]);sum+=width*logspan*q*density(nu,q,t);
     }
     return sum*t/(energy*scale);
    },3);
    ROOT::Math::AdaptiveIntegratorMultiDim ig(fn,1e-12,tolerance,panelcap);ig.SetMinPts(200);
    double lo[3]={std::log(tcuts[i-1]),0.,0.},hi[3]={std::log(tcuts[i]),1.,1.};double total=ig.Integral(lo,hi)*scale;
    value+=total;error+=ig.Error()*scale;evaluations+=ig.NEval();status=std::max(status,ig.Status());if(ig.NEval()>=int(panelcap))status=std::max(status,4);
    if(!first)out<<',';first=false;out<<"{\"t_lower\":"<<tcuts[i-1]<<",\"t_upper\":"<<tcuts[i]<<",\"value\":"<<total<<",\"error\":"<<ig.Error()*scale<<",\"status\":"<<ig.Status()<<",\"evaluations\":"<<ig.NEval()<<",\"cap\":"<<panelcap<<"}";
    std::cout<<"BS FM adaptive panel "<<i<<'/'<<tcuts.size()-1<<", native calls "<<calls<<", status "<<ig.Status()<<'\n'<<std::flush;
   }
  }
  out<<"],\"value\":";number(out,value);out<<",\"error\":";number(out,error);out<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"native_xsec_calls\":"<<calls<<",\"negative_native_samples\":"<<negative<<",\"target_mass\":"<<mass<<",\"lepton_mass\":"<<ml<<",\"threshold\":"<<phase.Threshold()<<",\"requested_tolerance\":"<<tolerance<<",\"requested_cap\":"<<requested_cap<<",\"mode\":"<<mode<<"}\n";out.flush();++count;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"BS FM total adapter complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
