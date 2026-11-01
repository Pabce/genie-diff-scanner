// Direct original Rein-Sehgal coherent-pion oracle. GENIE source is read-only.
#include <cmath>
#include <fstream>
#include <memory>
#include <set>
#include <algorithm>
#include <vector>
#include <sstream>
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
#include "Framework/ParticleData/PDGLibrary.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream&o,double x){if(std::isfinite(x))o<<x;else o<<"null";}
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="ReinSehgal"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_rs ReinSehgal INPUT NEW_OUTPUT [consumer::KEY=VALUE]");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find("::"),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+2,eq-c-2),v=s.substr(eq+1);Registry*r=nullptr;
  if(consumer=="model"&&std::set<std::string>{"COH-Ma","COH-Ro","COH-ReImAmpl","COH-UseModifiedPCAC"}.count(key))r=pool->FindRegistry("genie::ReinSehgalCOHPiPXSec","Default");
  else if(consumer=="integrator"&&std::set<std::string>{"gsl-integration-type","gsl-relative-tolerance","gsl-max-eval","gsl-min-eval","COH-Q2-min","COH-Q2-max","COH-t-max"}.count(key))r=pool->FindRegistry("genie::COHXSec","Default");
  else throw std::runtime_error("Unsupported override");
  r->UnLock();r->InhibitItemLocks();
  if(key=="gsl-integration-type")r->Set(key,v);
  else if(key=="COH-UseModifiedPCAC"){if(v!="0"&&v!="1")throw std::runtime_error("Boolean must be 0/1");r->Set(key,v=="1");}
  else if(key=="gsl-max-eval"||key=="gsl-min-eval")r->Set(key,std::stoi(v));
  else{double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");r->Set(key,value);}
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::ReinSehgalCOHPiPXSec","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing ReinSehgal model");
 auto*integrator=alg->SubAlg("XSec-Integrator");if(integrator->Id().Name()!="genie::COHXSec")throw std::runtime_error("Unexpected integrator");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,integrator->GetConfig());
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"nucleon_mass\":"<<constants::kNucleonMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"fermi\":"<<units::fermi<<",\"millibarn\":"<<units::mb<<",\"epsilon\":"<<controls::kASmallNum<<"},\"table\":{\"log10_min\":"<<utils::hadxs::kInelMinLog10P<<",\"log10_step\":"<<utils::hadxs::kIneldLog10P<<",\"low_momentum_scale\":0.1059,\"total\":[";
 for(int i=0;i<60;++i){if(i)out<<',';out<<utils::hadxs::kTotSig[i];}out<<"],\"inelastic\":[";for(int i=0;i<60;++i){if(i)out<<',';out<<utils::hadxs::kInelSig[i];}out<<"]},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","ReinSehgalCOHPiPXSec.xml","COHXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int target,probe,cc,mode;double e,x,y;size_t count=0;
 while(in>>target>>probe>>cc>>e>>x>>y>>mode){
  if(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)throw std::runtime_error("Neutrino probe required");if(cc!=0&&cc!=1)throw std::runtime_error("CC selector 0/1");
  int pion=cc?(probe>0?211:-211):111;
  std::unique_ptr<Interaction>s(cc?Interaction::COHCC(target,probe,pion,e):Interaction::COHNC(target,probe,pion,e));s->KinePtr()->Setx(x);s->KinePtr()->Sety(y);
  std::ostringstream panels;panels<<std::setprecision(17)<<"[";bool first_panel=true;
  double value=0,error=0;int status=0,evaluations=0;unsigned int cap=unsigned(y);double tolerance=x;
  if(mode!=3||!(tolerance>0)||cap<1000)throw std::runtime_error("Separate adaptive mode3: x=tolerance,y=evaluation cap");
  const auto&kps=s->PhaseSpace();auto xr=kps.Limits(kKVx),yr=kps.Limits(kKVy);
  if(kps.IsAboveThreshold()&&yr.max>yr.min){
    const double scale=1e-38*units::cm2;
    std::vector<double> cuts={yr.min,yr.max};
    for(int i=0;i<=58;++i){double momentum=std::pow(10.,utils::hadxs::kInelMinLog10P+i*utils::hadxs::kIneldLog10P);double cut=std::hypot(constants::kPionMass,momentum)/e;if(cut>yr.min&&cut<yr.max)cuts.push_back(cut);}
    const bool pcac=cc&&alg->GetConfig().GetBool("COH-UseModifiedPCAC");const double ml=s->FSPrimLepton()->Mass();
    if(pcac)for(double xb:{xr.min,xr.max}){double cut=1-ml*ml/(2*constants::kNucleonMass*e*xb);if(cut>yr.min&&cut<yr.max)cuts.push_back(cut);}
    std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
    const unsigned int panel_cap=cap/(cuts.size()-1);if(panel_cap<1000)throw std::runtime_error("Adaptive cap too small per declared panel");
    for(size_t i=1;i<cuts.size();++i){
      ROOT::Math::Functor function([&](const double* z){double lower=xr.min;if(pcac)lower=std::max(lower,ml*ml/(2*constants::kNucleonMass*e*(1-z[1])));if(lower>=xr.max)return 0.;double xx=lower+(xr.max-lower)*z[0];s->KinePtr()->Setx(xx);s->KinePtr()->Sety(z[1]);return xs->XSec(s.get(),kPSxyfE)*(xr.max-lower)/scale;},2);
      ROOT::Math::AdaptiveIntegratorMultiDim integral(function,1e-14,tolerance,panel_cap);integral.SetMinPts(200);
      double low[2]={0.,cuts[i-1]},high[2]={1.,cuts[i]};double pv=integral.Integral(low,high)*scale;value+=pv;error+=integral.Error()*scale;status=std::max(status,integral.Status());evaluations+=integral.NEval();
      if(integral.NEval()>=int(panel_cap))status=std::max(status,4);
      if(!first_panel)panels<<',';first_panel=false;panels<<"{\"y_lower\":"<<cuts[i-1]<<",\"y_upper\":"<<cuts[i]<<",\"value\":"<<pv<<",\"error\":"<<integral.Error()*scale<<",\"status\":"<<integral.Status()<<",\"evaluations\":"<<integral.NEval()<<",\"cap\":"<<panel_cap<<"}";
    }
  }

  panels<<"]";
  const auto&phase=s->PhaseSpace();auto xl=phase.Limits(kKVx),yl=phase.Limits(kKVy);
  out<<"{\"value\":";number(out,value);out<<",\"target_mass\":"<<PDGLibrary::Instance()->Find(target)->Mass()<<",\"lepton_mass\":"<<s->FSPrimLepton()->Mass()<<",\"threshold\":"<<phase.Threshold()<<",\"x_lower\":"<<xl.min<<",\"x_upper\":"<<xl.max<<",\"y_lower\":"<<yl.min<<",\"y_upper\":"<<yl.max<<",\"mode\":"<<mode<<",\"profile\":\"separate_native_xy_adaptive_hadxs_PCAC_panels_abs1e-14_scaled\",\"error\":"<<error<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"cap\":"<<cap<<",\"requested_relative_tolerance\":"<<tolerance<<",\"panels\":"<<panels.str()<<"}\n";
  if(++count%20000==0){out.flush();std::cout<<"RS coherent progress "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"RS coherent complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
