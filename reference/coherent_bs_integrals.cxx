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
std::pair<std::vector<double>,std::vector<double>> gauss(int n){
 if(n<2||n>256)throw std::runtime_error("Gaussian order must be2..256");
 std::vector<double>x(n),w(n);
 for(int i=0;i<(n+1)/2;++i){double z=std::cos(constants::kPi*(i+.75)/(n+.5)),pp=0.;
  for(int k=0;k<30;++k){double p1=1.,p2=0.;for(int j=1;j<=n;++j){double p3=p2;p2=p1;p1=((2*j-1)*z*p2-(j-1)*p3)/j;}pp=n*(z*p1-p2)/(z*z-1);double next=z-p1/pp;if(std::abs(next-z)<2e-15){z=next;break;}z=next;if(k==29)throw std::runtime_error("Gaussian root failed");}
  double p1=1.,p2=0.;for(int j=1;j<=n;++j){double p3=p2;p2=p1;p1=((2*j-1)*z*p2-(j-1)*p3)/j;}pp=n*(z*p1-p2)/(z*z-1);
  x[i]=(1-z)/2;x[n-1-i]=(1+z)/2;w[i]=w[n-1-i]=1/((1-z*z)*pp*pp);
 }return{x,w};
}
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="BergerSehgal"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_bs_integrals BergerSehgal INPUT NEW_OUTPUT [consumer::KEY=VALUE]");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find("::"),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+2,eq-c-2),v=s.substr(eq+1);Registry*r=nullptr;
  if(consumer=="model"&&std::set<std::string>{"COH-Ma","COH-Ro","CabibboAngle","COH-UseRSPionXSec"}.count(key))r=pool->FindRegistry("genie::BergerSehgalCOHPiPXSec2015","Default");
  else if(consumer=="integrator"&&std::set<std::string>{"gsl-integration-type","gsl-relative-tolerance","gsl-max-eval","gsl-min-eval","COH-Q2-min","COH-Q2-max","COH-t-max"}.count(key))r=pool->FindRegistry("genie::COHXSec","Default");
  else throw std::runtime_error("Unsupported override");
  r->UnLock();r->InhibitItemLocks();
  if(key=="gsl-integration-type")r->Set(key,v);
  else if(key=="COH-UseRSPionXSec"){if(v!="0"&&v!="1")throw std::runtime_error("Boolean must be 0/1");r->Set(key,v=="1");}
  else if(key=="gsl-max-eval"||key=="gsl-min-eval")r->Set(key,std::stoi(v));
  else{double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");r->Set(key,value);}
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::BergerSehgalCOHPiPXSec2015","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing BergerSehgal model");
 auto*integrator=alg->SubAlg("XSec-Integrator");if(integrator->Id().Name()!="genie::COHXSec")throw std::runtime_error("Unexpected integrator");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,integrator->GetConfig());
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"proton_mass\":"<<constants::kProtonMass<<",\"nucleon_mass\":"<<constants::kNucleonMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"fermi\":"<<units::fermi<<",\"millibarn\":"<<units::mb<<",\"epsilon\":"<<controls::kASmallNum<<"},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","BergerSehgalCOHPiPXSec2015.xml","COHXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int target,probe,cc,mode;double e,arg1,arg2;size_t count=0;
 while(in>>target>>probe>>cc>>e>>arg1>>arg2>>mode){
  if(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)throw std::runtime_error("Neutrino probe required");
  if((cc!=0&&cc!=1)||(mode!=2&&mode!=3))throw std::runtime_error("CC0/1;mode2 Gaussian orders or3 adaptive tolerance/cap");
  int pion=cc?(probe>0?211:-211):111;std::unique_ptr<Interaction>s(cc?Interaction::COHCC(target,probe,pion,e):Interaction::COHNC(target,probe,pion,e));s->SetBit(kISkipProcessChk);
  const auto&phase=s->PhaseSpace();auto yl=phase.YLim();double mass=s->InitState().Tgt().Mass(),ml=s->FSPrimLepton()->Mass(),mpi=cc?constants::kPionMass:constants::kPi0Mass,eps=controls::kASmallNum;
  double cap=integrator->GetConfig().GetDouble("COH-Q2-max");bool rs=alg->GetConfig().GetBool("COH-UseRSPionXSec");double low=e*yl.min,high=e*yl.max,scale=1e-38*units::cm2;
  std::vector<double>a={0.,2*mass*eps,0.,2*mass*(1-eps),2*mass,-4*e},b={eps,0.,cap,0.,-2*mass*mpi-mpi*mpi,4*e*e};
  // Panel locations only; density always calls the linked native model.
  if(!rs)for(double t:{1.,0.,.076,.080,.100,.148,.162,.226,.486,.584,.662,.766,.870,1.}){a.push_back(2*mass);b.push_back(-2*mass*(mpi+t)-mpi*mpi);}
  auto clipped=[&](std::vector<double> values,double lo,double hi){for(auto&v:values)v=std::clamp(v,lo,hi);std::sort(values.begin(),values.end());values.erase(std::unique(values.begin(),values.end()),values.end());return values;};
  std::vector<double>ncuts={low,high};for(double p:{1.9,1.2,1.9,1.5})ncuts.push_back(std::hypot(mpi,p));
  for(size_t i=0;i<6;++i)for(size_t j=i+1;j<a.size();++j)if(a[i]!=a[j])ncuts.push_back((b[j]-b[i])/(a[i]-a[j]));
  if(cc)for(size_t i=0;i<a.size();++i){double bb=b[i]+ml*ml-a[i]*e,c=-b[i]*e,d=bb*bb-4*a[i]*c;
   if(a[i]!=0&&d>0){ncuts.push_back((-bb-std::sqrt(d))/(2*a[i]));ncuts.push_back((-bb+std::sqrt(d))/(2*a[i]));}else if(a[i]==0&&bb!=0)ncuts.push_back(-c/bb);
  }
  if(high>low&&low>0)for(int i=1;i<8;++i)ncuts.push_back(std::exp(std::log(low)+(std::log(high)-std::log(low))*i/8.));
  if(high>low)ncuts=clipped(ncuts,low,high);else ncuts={low,low};
  auto qcuts=[&](double nu){double lo=std::max(eps,2*mass*eps*nu);if(cc)lo=std::max(lo,ml*ml*nu/(e-nu));double hi=std::min({cap,2*mass*(1-eps)*nu,2*mass*(nu-mpi)-mpi*mpi,4*e*(e-nu)});
   if(hi<=lo)return std::vector<double>{lo,lo};std::vector<double>v={lo,hi};for(size_t i=6;i<a.size();++i)v.push_back(a[i]*nu+b[i]);for(int i=1;i<6;++i)v.push_back(std::exp(std::log(lo)+(std::log(hi)-std::log(lo))*i/6.));return clipped(v,lo,hi);
  };
  unsigned long long calls=0;int status=0,evaluations=0;double value=0,error=0;
  auto density=[&](double nu,double q){s->KinePtr()->SetQ2(q);s->KinePtr()->Sety(nu/e);utils::kinematics::UpdateXFromQ2Y(s.get());++calls;double result=xs->XSec(s.get(),kPSQ2yfE);if(!std::isfinite(result)||result<0)throw std::runtime_error("Malformed native density");return result;};
  out<<"{\"profile\":"<<quote(mode==2?"native_BS100t_Q2y_Gauss_panels":"native_BS100t_Q2y_adaptive_panels")<<",\"panels\":[";bool first=true;
  if(phase.IsAboveThreshold()&&high>low){
   if(mode==2){if(arg1!=int(arg1)||arg2!=int(arg2))throw std::runtime_error("Integer orders required");auto[nz,nw]=gauss(int(arg1));auto[qz,qw]=gauss(int(arg2));
    for(size_t i=1;i<ncuts.size();++i){double total=0;for(size_t j=0;j<nz.size();++j){double nu=ncuts[i-1]+(ncuts[i]-ncuts[i-1])*nz[j],sum=0;auto qs=qcuts(nu);
      for(size_t k=1;k<qs.size();++k){double loglo=std::log(qs[k-1]),dw=std::log(qs[k])-loglo;if(dw<=0)continue;for(size_t l=0;l<qz.size();++l){double q=std::exp(loglo+dw*qz[l]);sum+=dw*q*qw[l]*density(nu,q);++evaluations;}}
      total+=(ncuts[i]-ncuts[i-1])*nw[j]*sum/e;}value+=total;if(!first)out<<',';first=false;out<<"{\"nu_lower\":"<<ncuts[i-1]<<",\"nu_upper\":"<<ncuts[i]<<",\"value\":"<<total<<"}";std::cout<<"BS Gaussian panel "<<i<<'/'<<ncuts.size()-1<<", native calls "<<calls<<'\n'<<std::flush;
    }
   }else{if(!(arg1>0)||arg2<1000)throw std::runtime_error("Positive tolerance/cap required");unsigned panelcap=std::max(1000,int(arg2)/(int(ncuts.size())-1));
    for(size_t i=1;i<ncuts.size();++i){ROOT::Math::Functor fn([&](const double*z){double sum=0,nu=z[0];auto qs=qcuts(nu);for(size_t k=1;k<qs.size();++k){double loglo=std::log(qs[k-1]),dw=std::log(qs[k])-loglo;if(dw<=0)continue;double q=std::exp(loglo+dw*z[1]);sum+=dw*q*density(nu,q);}return sum/(e*scale);},2);
     ROOT::Math::AdaptiveIntegratorMultiDim ig(fn,1e-12,arg1,panelcap);ig.SetMinPts(200);double lo[2]={ncuts[i-1],0.},hi[2]={ncuts[i],1.};double total=ig.Integral(lo,hi)*scale;value+=total;error+=ig.Error()*scale;evaluations+=ig.NEval();status=std::max(status,ig.Status());if(ig.NEval()>=int(panelcap))status=std::max(status,4);
     if(!first)out<<',';first=false;out<<"{\"nu_lower\":"<<ncuts[i-1]<<",\"nu_upper\":"<<ncuts[i]<<",\"value\":"<<total<<",\"error\":"<<ig.Error()*scale<<",\"status\":"<<ig.Status()<<",\"evaluations\":"<<ig.NEval()<<",\"cap\":"<<panelcap<<"}";std::cout<<"BS adaptive panel "<<i<<'/'<<ncuts.size()-1<<", native calls "<<calls<<'\n'<<std::flush;
    }
   }
  }
  out<<"],\"value\":";number(out,value);out<<",\"error\":";if(mode==2)out<<"null";else number(out,error);out<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"native_xsec_calls\":"<<calls<<",\"target_mass\":"<<mass<<",\"lepton_mass\":"<<ml<<",\"threshold\":"<<phase.Threshold()<<",\"requested_arg1\":"<<arg1<<",\"requested_arg2\":"<<arg2<<",\"mode\":"<<mode<<"}\n";out.flush();++count;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"BS total adapter complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
