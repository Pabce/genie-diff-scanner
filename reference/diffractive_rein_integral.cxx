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
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="ReinDFR"||std::ifstream(argv[3]).good())throw std::runtime_error("diffractive_rein_integral ReinDFR INPUT NEW_OUTPUT [consumer::KEY=VALUE]");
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
 int probe,cc,mode;double e,tolerance,requested_cap,unused;size_t count=0;
 while(in>>probe>>cc>>e>>tolerance>>requested_cap>>unused>>mode){
  if(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)throw std::runtime_error("Neutrino required");
  if((cc!=0&&cc!=1)||mode!=3||!(tolerance>0)||requested_cap<1000)throw std::runtime_error("mode3 rows: probe CC E tolerance evalcap unused 3");
  std::unique_ptr<Interaction>s(Interaction::DFRCC(1000010010,2212,probe,e));if(!cc)s->SetProcInfo(ProcessInfo(kScDiffractive,kIntWeakNC));
  const double mass=s->InitState().Tgt().HitNucMass(),ml=s->FSPrimLepton()->Mass(),mpi=cc?constants::kPionMass:constants::kPi0Mass,eps=controls::kASmallNum;
  const double maximum=std::min(KPhaseSpace::GetTMaxDFR(),integrator->GetConfig().GetDouble("DFR-t-max"));
  if(!(maximum>eps&&maximum<4*mass*mpi))throw std::runtime_error("Positive-Epi adaptive profile requires epsilon<tcap<4 M mpi");
  const auto&phase=s->PhaseSpace();auto yr=phase.YLim(),wr=phase.WLim();unsigned cap=unsigned(requested_cap);double value=0,error=0;int status=0,evaluations=0;unsigned long long calls=0;
  std::vector<double>cuts={yr.min,yr.max};
  for(int k=0;k<=58;++k){double momentum=std::pow(10.,utils::hadxs::kInelMinLog10P+k*utils::hadxs::kIneldLog10P);for(double t:{eps,maximum}){double yy=(std::hypot(mpi,momentum)+t/(2*mass))/e;if(yy>yr.min&&yy<yr.max)cuts.push_back(yy);}}
  std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
  out<<"{\"profile\":\"separate_current_state_native_y_Q2_t_adaptive_with_inner_pion_panels\",\"panels\":[";bool first_panel=true;
  if(phase.IsAboveThreshold()&&yr.max>yr.min){
   unsigned panelcap=cap/(cuts.size()-1);if(panelcap<1000)throw std::runtime_error("Too small per-panel cap");
   auto tmin=[&](double q,double nu){s->KinePtr()->Setx(q/(2*mass*nu));s->KinePtr()->Sety(nu/e);utils::kinematics::UpdateWQ2FromXY(s.get());return phase.TLim().min;};
   const double scale=1e-38*units::cm2;
   for(size_t i=1;i<cuts.size();++i){
    ROOT::Math::Functor function([&](const double*z){
     const double y=z[0],nu=e*y,final=e-nu,k2=final*final-ml*ml;if(k2<0)return 0.;double momentum=std::sqrt(k2);
     double qlo=std::max({controls::kMinQ2Limit,2*e*(final-momentum)-ml*ml,2*mass*nu*eps,mass*mass+2*mass*nu-wr.max*wr.max});
     double qhi=std::min({2*e*(final+momentum)-ml*ml,2*mass*nu*(1-eps),mass*mass+2*mass*nu-wr.min*wr.min});
     const double thi=std::min(maximum,2*mass*(nu-mpi));if(qhi<=qlo||thi<=eps)return 0.;
     double lower=tmin(qlo,nu),upper=tmin(qhi,nu);if(thi<=lower)return 0.;
     if(thi<upper){double pp=std::sqrt(std::max(0.,std::pow(nu-thi/(2*mass),2)-mpi*mpi));double recoil=std::sqrt(thi+thi*thi/(4*mass*mass));qhi=std::clamp(std::pow(pp+recoil,2)-nu*nu,qlo,qhi);}
     if(qhi<=qlo)return 0.;double q=qlo+(qhi-qlo)*z[1],tlo=std::max(eps,tmin(q,nu));if(tlo>=thi)return 0.;
     std::vector<double>ts={tlo,thi};
     for(int k=0;k<=58;++k){double pp=std::pow(10.,utils::hadxs::kInelMinLog10P+k*utils::hadxs::kIneldLog10P);double t=2*mass*(nu-std::hypot(mpi,pp));if(t>tlo&&t<thi)ts.push_back(t);}
     std::sort(ts.begin(),ts.end());ts.erase(std::unique(ts.begin(),ts.end()),ts.end());double result=0.;
     for(size_t k=1;k<ts.size();++k){double t=ts[k-1]+(ts[k]-ts[k-1])*z[2];s->KinePtr()->Setx(q/(2*mass*nu));s->KinePtr()->Sety(y);s->KinePtr()->Sett(t);utils::kinematics::UpdateWQ2FromXY(s.get());result+=xs->XSec(s.get(),kPSxytfE)*(ts[k]-ts[k-1]);++calls;}
     return result*(qhi-qlo)/(2*mass*nu)/scale;
    },3);
    ROOT::Math::AdaptiveIntegratorMultiDim ig(function,1e-14,tolerance,panelcap);ig.SetMinPts(200);double lo[3]={cuts[i-1],0.,0.},hi[3]={cuts[i],1.,1.};double pv=ig.Integral(lo,hi)*scale;value+=pv;error+=ig.Error()*scale;evaluations+=ig.NEval();status=std::max(status,ig.Status());if(ig.NEval()>=int(panelcap))status=std::max(status,4);
    if(!first_panel)out<<',';first_panel=false;out<<"{\"y_lower\":"<<cuts[i-1]<<",\"y_upper\":"<<cuts[i]<<",\"value\":"<<pv<<",\"error\":"<<ig.Error()*scale<<",\"status\":"<<ig.Status()<<",\"evaluations\":"<<ig.NEval()<<",\"cap\":"<<panelcap<<"}";
    if(i%10==0)std::cout<<"Rein DFR adaptive panel "<<i<<'/'<<cuts.size()-1<<", calls "<<calls<<'\n'<<std::flush;
   }
  }
  out<<"],\"value\":";number(out,value);out<<",\"error\":";number(out,error);out<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"native_xsec_calls\":"<<calls<<",\"cap\":"<<cap<<",\"requested_tolerance\":"<<tolerance<<",\"mass\":"<<mass<<",\"lepton_mass\":"<<ml<<",\"threshold\":"<<phase.Threshold()<<",\"mode\":"<<mode<<"}\n";++count;out.flush();
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Rein DFR separate adaptive complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
