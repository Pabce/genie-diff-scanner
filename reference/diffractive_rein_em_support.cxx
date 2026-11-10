// Free-proton Rein diffraction: fresh and explicitly preupdated native states.
#include <cmath>
#include <fstream>
#include <memory>
#include <set>
#include <algorithm>
#include <vector>
#include <Math/Functor.h>
#include <Math/Polynomial.h>
#include <Math/AdaptiveIntegratorMultiDim.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#define private public
#include "Framework/Algorithm/AlgConfigPool.h"
#undef private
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
using Poly=std::vector<double>;
Poly convolution(const Poly&a,const Poly&b){Poly r(a.size()+b.size()-1,0.);for(size_t i=0;i<a.size();++i)for(size_t j=0;j<b.size();++j)r[i+j]+=a[i]*b[j];return r;}
void append_roots(std::vector<double>&out,Poly a,double lo,double hi){
 while(a.size()>1&&a.back()==0.)a.pop_back();if(a.size()==1)return;
 double scale=0.;for(double x:a)scale=std::max(scale,std::abs(x));for(double&x:a)x/=scale;
 ROOT::Math::Polynomial p(unsigned(a.size()-1));p.SetParameters(a.data());
 // GSL complex polynomial roots are independent of the pure implicit solver.
 // These are redundant numerical panel cuts only, never physical vetoes.
 for(auto z:p.FindNumRoots()){
  double x=z.real();if(std::abs(z.imag())>1e-8*std::max(1.,std::abs(x))||!(x>lo&&x<hi))continue;
  double value=0.,bound=0.;for(auto it=a.rbegin();it!=a.rend();++it){value=value*x+*it;bound=bound*std::abs(x)+std::abs(*it);}
  if(std::abs(value)>1e-9*bound)throw std::runtime_error("Support-panel polynomial residual");out.push_back(x);
 }
}
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="ReinDFR"||std::ifstream(argv[3]).good())throw std::runtime_error("diffractive_rein_em_support ReinDFR INPUT NEW_OUTPUT [consumer::KEY=VALUE]");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DFR");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find("::"),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+2,eq-c-2),v=s.substr(eq+1);Registry*r=nullptr;
  if(consumer=="model"&&std::set<std::string>{"DFR-Ma","DFR-Beta"}.count(key))r=pool->FindRegistry("genie::ReinDFRPXSec","Default");
  else if(consumer=="phase"&&key=="DFR-t-max")r=pool->CommonList("Param","Diffractive");
  else if(consumer=="phase"&&key=="EM-Q2-min"){
   r=pool->CommonList("Param","Kinematics");
   if(!r){r=new Registry("Kinematics",false);pool->fRegistryPool.emplace("CommonParamList/Kinematics",r);
          pool->fConfigKeyList.push_back("CommonParamList/Kinematics");}
  }
  else if(consumer=="integrator"&&std::set<std::string>{"DFR-t-max","gsl-integration-type","gsl-relative-tolerance","gsl-max-eval","gsl-min-eval"}.count(key))r=pool->FindRegistry("genie::DFRXSec","Default");
  else throw std::runtime_error("Unsupported override");
  if(!r)throw std::runtime_error("Missing requested registry");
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
 out<<",\"em_q2_min_resolved\":"<<KPhaseSpace::GetQ2MinEM();
 out<<",\"em_q2_source\":"<<quote(pool->CommonList("Param","Kinematics")?"Kinematics":"native_fallback");
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"proton_mass\":"<<PDGLibrary::Instance()->Find(2212)->Mass()<<",\"pion_mass\":"<<constants::kPionMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"millibarn\":"<<units::mb<<"},\"phase_constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"lightest_charm_hadron_mass\":"<<constants::kLightestChmHad<<",\"small_number\":"<<controls::kASmallNum<<",\"photon_test\":"<<constants::kPhotontest<<",\"weak_q2_min\":"<<controls::kMinQ2Limit<<",\"em_q2_min\":0.02},\"table\":{\"log10_min\":"<<utils::hadxs::kInelMinLog10P<<",\"log10_step\":"<<utils::hadxs::kIneldLog10P<<",\"low_momentum_scale\":0.1059,\"total\":[";
 for(int i=0;i<60;++i){if(i)out<<',';out<<utils::hadxs::kTotSig[i];}out<<"]},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","ReinDFRPXSec.xml","DFRXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int probe,cc,mode;double e,arg1,arg2,unused;size_t count=0;
 while(in>>probe>>cc>>e>>arg1>>arg2>>unused>>mode){
  if(!PDGLibrary::Instance()->Find(probe,false))throw std::runtime_error("Native PDG entry required");
  if(cc!=2||mode!=4)throw std::runtime_error("EM current and Gaussian rule required");
  std::unique_ptr<Interaction>s(Interaction::DFRCC(1000010010,2212,probe,e));
  s->SetProcInfo(ProcessInfo(kScDiffractive,kIntEM));
  double beam_mass=PDGLibrary::Instance()->Find(probe)->Mass();
  s->InitStatePtr()->SetProbeP4(TLorentzVector(0.,0.,std::sqrt((e-beam_mass)*(e+beam_mass)),e));
  const double mass=s->InitState().Tgt().HitNucMass(),ml=s->FSPrimLepton()->Mass(),mpi=constants::kPi0Mass,eps=0.;
  const double floor=std::max(0.,KPhaseSpace::GetQ2MinEM());
  const double maximum=KPhaseSpace::GetTMaxDFR(),ma2=std::pow(alg->GetConfig().GetDouble("DFR-Ma"),2);
  if(!(maximum>0.&&std::isfinite(maximum)))throw std::runtime_error("Positive finite phase cap required");
  const auto&phase=s->PhaseSpace();auto wr=phase.WLim();double nlo=mpi,nhi=e-ml;
  const double tmax=std::max(eps,std::min(maximum,2*mass*(nhi-mpi))),scale=1e-38*units::cm2;
  std::vector<double>tcuts={eps,tmax,std::clamp(2*mass*(nlo-mpi),eps,tmax)};
  const double cluster=ml+mpi,ss=mass*mass+2*mass*e+ml*ml,sroot=std::sqrt(ss),initial=(ss-mass*mass-ml*ml)/(2*sroot),final=(ss+cluster*cluster-mass*mass)/(2*sroot);
  const double onset=2*initial*(final-std::sqrt(std::max(0.,final*final-cluster*cluster)))-cluster*cluster;
  tcuts.push_back(std::clamp(onset,eps,tmax));
  for(int k=0;k<=4;++k)tcuts.push_back(eps+(tmax-eps)*k/4.);
  std::sort(tcuts.begin(),tcuts.end());tcuts.erase(std::unique(tcuts.begin(),tcuts.end()),tcuts.end());
  auto tmin=[&](double q,double nu){s->KinePtr()->Setx(q/(2*mass*nu));s->KinePtr()->Sety(nu/e);utils::kinematics::UpdateWQ2FromXY(s.get());return phase.TLim().min;};
  unsigned long long calls=0;double value=0,error=0;int status=0,evaluations=0;
  const double k=mass*e, ml2=ml*ml, b0=2*ml2+2*k, lead=ss-2*k;
  const Poly Gq={(2*ss*ml2-2*k*(b0+ml2))/lead,4*k*mass/lead};
  const Poly G0={(ss*ml2*ml2-2*k*ml2*b0+4*k*k*ml2)/lead,4*k*mass*ml2/lead};
  auto pcuts=[&](double t){double elo=std::max(mpi,nlo-t/(2*mass)),ehi=std::max(elo,nhi-t/(2*mass));double plo=std::sqrt(std::max(0.,elo*elo-mpi*mpi)),phi=std::sqrt(std::max(0.,ehi*ehi-mpi*mpi));std::vector<double>p={plo,phi};
   for(int k=0;k<=58;++k){double pp=std::pow(10.,utils::hadxs::kInelMinLog10P+k*utils::hadxs::kIneldLog10P);if(pp>plo&&pp<phi)p.push_back(pp);}
   const double pi2=mpi*mpi;
   std::vector<std::pair<double,double>> curves={{0.,floor},{2*mass*eps,0.},{2*mass,mass*mass-wr.max*wr.max},{2*mass*(1-eps),0.},{2*mass,mass*mass-wr.min*wr.min}};
   std::vector<double>nu_cuts;
   for(auto[a,b]:curves){
    append_roots(nu_cuts,{b*b+Gq[0]*b+G0[0],2*a*b+Gq[0]*a+Gq[1]*b+G0[1],a*a+Gq[1]*a},nlo,nhi);
    append_roots(nu_cuts,{t*t-b*t*t/(mass*mass)+2*t*(pi2-b)+(pi2+b)*(pi2+b),2*t*t/mass-a*t*t/(mass*mass)+2*t*(-a+(pi2+b)/mass)+2*a*(pi2+b),-4*t+2*t*a/mass+a*a},nlo,nhi);
   }
   for(size_t i=0;i<curves.size();++i)for(size_t j=0;j<i;++j){double a=curves[i].first-curves[j].first,b=curves[i].second-curves[j].second;if(a!=0){double n=-b/a;if(n>nlo&&n<nhi)nu_cuts.push_back(n);}}
   Poly A={-t*t/(mass*mass)-2*t+2*pi2-Gq[0],2*t/mass-Gq[1]};
   Poly B={t*t+2*t*pi2+pi2*pi2-G0[0],2*t*t/mass+2*t*pi2/mass-G0[1],-4*t};
   Poly H=convolution(B,B),middle=convolution(convolution(Gq,B),A),last=convolution(G0,convolution(A,A));
   for(size_t i=0;i<H.size();++i){H[i]-=middle[i];if(i<last.size())H[i]+=last[i];}append_roots(nu_cuts,H,nlo,nhi);
   for(double n:nu_cuts){double ep=n-t/(2*mass);if(ep>=mpi){double pp=std::sqrt(std::max(0.,ep*ep-pi2));if(pp>plo&&pp<phi)p.push_back(pp);}}
   std::sort(p.begin(),p.end());p.erase(std::unique(p.begin(),p.end()),p.end());return p;};
  auto density=[&](double t,double p){
   const double epi=std::hypot(mpi,p),nu=epi+t/(2*mass);
   const double b=Gq[0]+Gq[1]*nu,c=G0[0]+G0[1]*nu,disc=b*b-4*c;
   if(disc<0)return 0.;const double high=(-b+std::sqrt(disc))/2,low=high!=0?c/high:(-b-std::sqrt(disc))/2;
   double qlo=std::max({floor,low,2*mass*nu*eps,mass*mass+2*mass*nu-wr.max*wr.max});
   double qhi=std::min({high,2*mass*nu*(1-eps),mass*mass+2*mass*nu-wr.min*wr.min});if(qhi<=qlo)return 0.;
   double lower=tmin(qlo,nu),upper=tmin(qhi,nu);if(!std::isfinite(lower)||!std::isfinite(upper)||t<=lower)return 0.;
   if(t<upper){double recoil=std::sqrt(t+t*t/(4*mass*mass));qhi=std::clamp((p+recoil)*(p+recoil)-nu*nu,qlo,qhi);}if(qhi<=qlo)return 0.;
   double q=(qlo+qhi)/2;s->KinePtr()->Setx(q/(2*mass*nu));s->KinePtr()->Sety(nu/e);s->KinePtr()->Sett(t);utils::kinematics::UpdateWQ2FromXY(s.get());double mid=xs->XSec(s.get(),kPSxytfE);++calls;
   // Exact contraction of the sole Q2-dependent factor. Native XSec remains
   // the response provider; bounds and pion table are resolved in this process.
   double qfactor=(qhi-qlo)*(ma2+q)*(ma2+q)/((ma2+qlo)*(ma2+qhi));
   return mid*qfactor*p/(2*mass*e*nu*epi);
  };
  out<<"{\"profile\":"<<quote(mode==4?"fresh_EM_point_native_exact_Q2_t_Ppi_support_crossings_onset_square_Gauss":"fresh_EM_point_native_exact_Q2_t_Ppi_support_crossings_onset_square_adaptive")<<",\"panels\":[";bool first=true;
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
