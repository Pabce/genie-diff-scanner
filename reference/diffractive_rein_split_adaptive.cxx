// Free-proton Rein diffraction: fresh and explicitly preupdated native states.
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
 if(argc<4||std::string(argv[1])!="ReinDFR"||std::ifstream(argv[3]).good())throw std::runtime_error("diffractive_rein_split_adaptive ReinDFR INPUT NEW_OUTPUT [consumer::KEY=VALUE]");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DFR");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find("::"),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+2,eq-c-2),v=s.substr(eq+1);Registry*r=nullptr;
  if(consumer=="model"&&std::set<std::string>{"DFR-Ma","DFR-Beta"}.count(key))r=pool->FindRegistry("genie::ReinDFRPXSec","Default");
  else if(consumer=="phase"&&key=="DFR-t-max")r=pool->CommonList("Param","Diffractive");
  else if(consumer=="integrator"&&std::set<std::string>{"DFR-t-max","gsl-integration-type","gsl-relative-tolerance","gsl-max-eval","gsl-min-eval"}.count(key))r=pool->FindRegistry("genie::DFRXSec","Default");
  else throw std::runtime_error("Unsupported override");
  r->UnLock();r->InhibitItemLocks();
  if(key=="gsl-integration-type")r->Set(key,v);
  else if(key=="gsl-max-eval"||key=="gsl-min-eval")r->Set(key,std::stoi(v));
  else{double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");r->Set(key,value);}
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::ReinDFRPXSec","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing ReinDFR model");
 auto*integrator=alg->SubAlg("XSec-Integrator");if(integrator->Id().Name()!="genie::DFRXSec")throw std::runtime_error("Unexpected integrator");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,integrator->GetConfig());
 out<<",\"phase_registry\":";registry(out,*pool->CommonList("Param","Diffractive"));
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"proton_mass\":"<<PDGLibrary::Instance()->Find(2212)->Mass()<<",\"pion_mass\":"<<constants::kPionMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"millibarn\":"<<units::mb<<"},\"phase_constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"lightest_charm_hadron_mass\":"<<constants::kLightestChmHad<<",\"small_number\":"<<controls::kASmallNum<<",\"photon_test\":"<<constants::kPhotontest<<",\"weak_q2_min\":"<<controls::kMinQ2Limit<<",\"em_q2_min\":0.02},\"table\":{\"log10_min\":"<<utils::hadxs::kInelMinLog10P<<",\"log10_step\":"<<utils::hadxs::kIneldLog10P<<",\"low_momentum_scale\":0.1059,\"total\":[";
 for(int i=0;i<60;++i){if(i)out<<',';out<<utils::hadxs::kTotSig[i];}out<<"]},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","ReinDFRPXSec.xml","DFRXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int probe,cc,mode;double e,arg1,arg2,unused;size_t count=0;
 while(in>>probe>>cc>>e>>arg1>>arg2>>unused>>mode){
  if(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)throw std::runtime_error("Neutrino required");
  if((cc!=0&&cc!=1)||(mode!=4&&mode!=5))throw std::runtime_error("Modes:4 Gaussian(torder,porder),5 adaptive(tolerance,cap)");
  std::unique_ptr<Interaction>s(Interaction::DFRCC(1000010010,2212,probe,e));if(!cc)s->SetProcInfo(ProcessInfo(kScDiffractive,kIntWeakNC));
  const double mass=s->InitState().Tgt().HitNucMass(),ml=s->FSPrimLepton()->Mass(),mpi=cc?constants::kPionMass:constants::kPi0Mass,eps=controls::kASmallNum;
  const double maximum=std::min(KPhaseSpace::GetTMaxDFR(),integrator->GetConfig().GetDouble("DFR-t-max")),ma2=std::pow(alg->GetConfig().GetDouble("DFR-Ma"),2);
  if(!(maximum>eps&&maximum<4*mass*mpi))throw std::runtime_error("Positive-Epi reduced profile requires epsilon<tcap<4 M mpi");
  const auto&phase=s->PhaseSpace();auto yr=phase.YLim(),wr=phase.WLim();double nlo=e*yr.min,nhi=e*yr.max;
  const double tmax=std::max(eps,std::min(maximum,2*mass*(nhi-mpi))),scale=1e-38*units::cm2;
  std::vector<double>tcuts={eps,tmax,std::clamp(2*mass*(nlo-mpi),eps,tmax)};
  const double cluster=ml+mpi,ss=mass*mass+2*mass*e,sroot=std::sqrt(ss),initial=(ss-mass*mass)/(2*sroot),final=(ss+cluster*cluster-mass*mass)/(2*sroot);
  const double onset=2*initial*(final-std::sqrt(std::max(0.,final*final-cluster*cluster)))-cluster*cluster;
  tcuts.push_back(std::clamp(onset,eps,tmax));
  for(int k=0;k<=4;++k)tcuts.push_back(eps+(tmax-eps)*k/4.);
  std::sort(tcuts.begin(),tcuts.end());tcuts.erase(std::unique(tcuts.begin(),tcuts.end()),tcuts.end());
  auto tmin=[&](double q,double nu){s->KinePtr()->Setx(q/(2*mass*nu));s->KinePtr()->Sety(nu/e);utils::kinematics::UpdateWQ2FromXY(s.get());return phase.TLim().min;};
  unsigned long long calls=0;double value=0,error=0;int status=0,evaluations=0;
  auto pcuts=[&](double t){double elo=std::max(mpi,nlo-t/(2*mass)),ehi=std::max(elo,nhi-t/(2*mass));double plo=std::sqrt(std::max(0.,elo*elo-mpi*mpi)),phi=std::sqrt(std::max(0.,ehi*ehi-mpi*mpi));std::vector<double>p={plo,phi};
   for(int k=0;k<=58;++k){double pp=std::pow(10.,utils::hadxs::kInelMinLog10P+k*utils::hadxs::kIneldLog10P);if(pp>plo&&pp<phi)p.push_back(pp);}std::sort(p.begin(),p.end());p.erase(std::unique(p.begin(),p.end()),p.end());return p;};
  auto density=[&](double t,double p){
   const double epi=std::hypot(mpi,p),nu=epi+t/(2*mass),final=e-nu,k2=final*final-ml*ml;if(k2<0)return 0.;double momentum=std::sqrt(k2);
   double qlo=std::max({controls::kMinQ2Limit,2*e*(final-momentum)-ml*ml,2*mass*nu*eps,mass*mass+2*mass*nu-wr.max*wr.max});
   double qhi=std::min({2*e*(final+momentum)-ml*ml,2*mass*nu*(1-eps),mass*mass+2*mass*nu-wr.min*wr.min});if(qhi<=qlo)return 0.;
   double lower=tmin(qlo,nu),upper=tmin(qhi,nu);if(!std::isfinite(lower)||!std::isfinite(upper)||t<=lower)return 0.;
   if(t<upper){double recoil=std::sqrt(t+t*t/(4*mass*mass));qhi=std::clamp((p+recoil)*(p+recoil)-nu*nu,qlo,qhi);}if(qhi<=qlo)return 0.;
   double q=(qlo+qhi)/2;s->KinePtr()->Setx(q/(2*mass*nu));s->KinePtr()->Sety(nu/e);s->KinePtr()->Sett(t);utils::kinematics::UpdateWQ2FromXY(s.get());double mid=xs->XSec(s.get(),kPSxytfE);++calls;
   // Exact contraction of the sole Q2-dependent factor. Native XSec remains
   // the response provider; bounds and pion table are resolved in this process.
   double qfactor=(qhi-qlo)*(ma2+q)*(ma2+q)/((ma2+qlo)*(ma2+qhi));
   return mid*qfactor*p/(2*mass*e*nu*epi);
  };
  out<<"{\"profile\":"<<quote(mode==4?"current_state_native_exact_Q2_t_Ppi_onset_square_Gauss":"current_state_native_exact_Q2_t_Ppi_onset_square_adaptive")<<",\"panels\":[";bool first=true;
  if(phase.IsAboveThreshold()&&nhi>nlo){
   if(mode==4){
    if(arg1!=int(arg1)||arg2!=int(arg2))throw std::runtime_error("Integer Gaussian orders required");auto[tz,tw]=gauss(int(arg1));auto[pz,pw]=gauss(int(arg2));
    for(size_t i=1;i<tcuts.size();++i){double total=0;for(size_t j=0;j<tz.size();++j){double t=tcuts[i-1]+(tcuts[i]-tcuts[i-1])*tz[j]*tz[j];auto ps=pcuts(t);double sum=0;
      for(size_t k=1;k<ps.size();++k)for(size_t l=0;l<pz.size();++l){sum+=(ps[k]-ps[k-1])*pw[l]*density(t,ps[k-1]+(ps[k]-ps[k-1])*pz[l]);++evaluations;}total+=(tcuts[i]-tcuts[i-1])*tw[j]*2*tz[j]*sum;}
     value+=total;if(!first)out<<',';first=false;out<<"{\"t_lower\":"<<tcuts[i-1]<<",\"t_upper\":"<<tcuts[i]<<",\"value\":"<<total<<"}";std::cout<<"DFR reduced Gaussian panel "<<i<<'/'<<tcuts.size()-1<<", native calls "<<calls<<'\n'<<std::flush;
    }
   }else{
    if(!(arg1>0)||arg2<1000)throw std::runtime_error("Positive adaptive tolerance and cap required");unsigned panelcap=unsigned(arg2)/(tcuts.size()-1);
    for(size_t i=1;i<tcuts.size();++i){ROOT::Math::Functor fn([&](const double*z){double t=tcuts[i-1]+(tcuts[i]-tcuts[i-1])*z[0]*z[0],jac=2*z[0]*(tcuts[i]-tcuts[i-1]);double sum=0;auto ps=pcuts(t);for(size_t k=1;k<ps.size();++k)sum+=(ps[k]-ps[k-1])*density(t,ps[k-1]+(ps[k]-ps[k-1])*z[1]);return jac*sum/scale;},2);
     ROOT::Math::AdaptiveIntegratorMultiDim ig(fn,1e-14,arg1,panelcap);ig.SetMinPts(200);double lo[2]={0.,0.},hi[2]={1.,1.};double total=ig.Integral(lo,hi)*scale;value+=total;error+=ig.Error()*scale;evaluations+=ig.NEval();status=std::max(status,ig.Status());if(ig.NEval()>=int(panelcap))status=std::max(status,4);
     if(!first)out<<',';first=false;out<<"{\"t_lower\":"<<tcuts[i-1]<<",\"t_upper\":"<<tcuts[i]<<",\"value\":"<<total<<",\"error\":"<<ig.Error()*scale<<",\"status\":"<<ig.Status()<<",\"evaluations\":"<<ig.NEval()<<",\"cap\":"<<panelcap<<"}";std::cout<<"DFR reduced adaptive panel "<<i<<'/'<<tcuts.size()-1<<", native calls "<<calls<<'\n'<<std::flush;
    }
   }
  }
  out<<"],\"value\":";number(out,value);out<<",\"error\":";if(mode==4)out<<"null";else number(out,error);
  out<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"native_xsec_calls\":"<<calls<<",\"requested_arg1\":"<<arg1<<",\"requested_arg2\":"<<arg2<<",\"mass\":"<<mass<<",\"lepton_mass\":"<<ml<<",\"threshold\":"<<phase.Threshold()<<",\"mode\":"<<mode<<"}\n";++count;out.flush();
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Rein DFR reduced native complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
