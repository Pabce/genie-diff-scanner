// Independent deterministic quadrature of native MK2020 XSec; total observer remains unchanged.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include <algorithm>
#include <vector>
#include "catalogue_json.h"
#include <Math/IntegratorMultiDim.h>
#include <Math/AdaptiveIntegratorMultiDim.h>
#include "Physics/Resonance/XSection/SPPXSecWithCache.h"
#include "Framework/Numerical/GSLUtils.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/Interaction/SppChannel.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;

// Independent Legendre recurrence/Newton construction, no Python/JAX table input.
std::vector<std::pair<double,double>> gauss(int n){
 if(n<2||n>128)throw std::runtime_error("Orders must be 2..128");
 std::vector<std::pair<double,double>> rule(n);
 for(int i=0;i<(n+1)/2;++i){
  long double z=std::cos(acosl(-1.L)*(i+.75L)/(n+.5L)),p=0,dp=0;
  for(int iteration=0;iteration<100;++iteration){
   long double a=1,b=0;
   for(int j=1;j<=n;++j){long double c=b;b=a;a=((2*j-1)*z*b-(j-1)*c)/j;}
   p=a;dp=n*(z*a-b)/(z*z-1);long double next=z-p/dp;
   if(fabsl(next-z)<1e-19L){z=next;break;}z=next;
  }
  double weight=2/((1-z*z)*dp*dp);rule[i]={-double(z),weight};rule[n-1-i]={double(z),weight};
 }
 return rule;
}

int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: res_mk_quadrature NoPauliBlock|Default INPUT OUTPUT [KEY=VALUE ...]");
 std::string profile=argv[1];if(profile!="Default"&&profile!="NoPauliBlock")throw std::runtime_error("Unknown profile");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::set<std::string> allowed={"RES-Omega","RES-Ma","RES-Mv","RES-CA50","RES-CC-XSecScale","RES-NC-XSecScale","CKM-Vud","WeinbergAngle","GVCAL-Cv3","GVCAL-Cv4","GVCAL-Cv51","GVCAL-Cv52","FermiConstant","MK-fPi","QEL-FA0","QEL-Ma","MK-Frho0","MK-NonResBkg-VWmin","MK-NonResBkg-VWmax","MK-NonResBkg-V0","MK-NonResBkg-V1","MK-NonResBkg-V2","MK-NonResBkg-V3","Mass-rho770","MK-WMax","AnomMagnMoment-P","AnomMagnMoment-N","EL-Mv","Galster-Gen-p","Wcut","gsl-relative-tolerance"};
 auto*reg=AlgConfigPool::Instance()->CommonList("Param","Tunable");reg->UnLock();reg->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');auto key=s.substr(0,eq);if(key=="ResonanceNameList")reg->Set(key,s.substr(eq+1));else if(key=="gsl-integration-type")reg->Set(key,s.substr(eq+1));else if(key=="gsl-max-eval"||key=="gsl-min-eval")reg->Set(key,std::stoi(s.substr(eq+1)));else if(key=="UseAuthorCode")reg->Set(key,std::stoi(s.substr(eq+1))!=0);else if(allowed.count(key))reg->Set(key,std::stod(s.substr(eq+1)));else throw std::runtime_error("Unknown override");}reg->RestoreItemLocks();reg->Lock();
 const auto*model=AlgFactory::Instance()->GetAlgorithm("genie::MKSPPPXSec2020",profile);const auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);
 const char*names[]={"P33(1232)","S11(1535)","D13(1520)","S11(1650)","D13(1700)","D15(1675)","S31(1620)","D33(1700)","P11(1440)","P33(1600)","P13(1720)","F15(1680)","P31(1910)","P33(1920)","F35(1905)","F37(1950)","P11(1710)","F17(1970)"};
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"profile\":"<<quote(profile)<<",\"registry\":";registry(out,model->GetConfig());out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"providers\":{";bool first=true;for(auto name:{"CCFormFactorsAlg","EMFormFactorsAlg"}){if(!first)out<<',';first=false;auto*ff=model->SubAlg(name);out<<quote(name)<<":{\"registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());if(std::string(name)=="CCFormFactorsAlg"){out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());}out<<'}';}
 out<<"},\"resonances\":[";for(int r=0;r<18;++r){if(r)out<<',';auto res=utils::res::FromString(names[r]);out<<"{\"name\":"<<quote(names[r])<<",\"mass\":"<<utils::res::Mass(res)<<",\"width\":"<<utils::res::Width(res)<<",\"branching\":"<<SppChannel::BranchingRatio(res)<<",\"angular_momentum\":"<<utils::res::AngularMom(res)<<",\"cj\":"<<utils::res::Cjsgn_plus(res)<<",\"ds\":"<<utils::res::Dsgn(res)<<'}';}
 out<<"],\"masses\":{";first=true;for(int pdg:{11,13,15,111,211,-211,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"resolved_xml\":{";first=true;for(auto name:{"CommonParam.xml","MKSPPPXSec2020.xml","SPPXSec.xml","MKFFCC.xml","MKFFEM.xml","GalsterELFormFactorsModel.xml","DipoleAxialFormFactorModel.xml","RSHelicityAmplModelCC.xml","RSHelicityAmplModelNCp.xml","RSHelicityAmplModelNCn.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int channel,probe,dimension;double energy,w,q2,ctp,phi;size_t count=0;
 while(in>>channel>>probe>>energy>>w>>q2>>ctp>>phi>>dimension){
  if(channel<1||channel>14||dimension<6||dimension>7)throw std::runtime_error("Invalid row");
  auto ch=static_cast<SppChannel_t>(channel);bool cc=channel<=3||(channel>=8&&channel<=10);int hit=SppChannel::InitStateNucleon(ch),nuc=SppChannel::FinStateNucleon(ch),pion=SppChannel::FinStatePion(ch);
  std::unique_ptr<Interaction> state(cc?Interaction::RESCC(hit==2212?1000010010:1000000010,hit,probe,energy):Interaction::RESNC(hit==2212?1000010010:1000000010,hit,probe,energy));
  state->ProcInfoPtr()->Set(kScSinglePion,cc?kIntWeakCC:kIntWeakNC);state->SetBit(kIAssumeFreeNucleon);state->ExclTagPtr()->SetNNucleons(nuc==2212,nuc==2112);state->ExclTagPtr()->SetNPions(pion==211,pion==111,pion==-211);state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q2);state->KinePtr()->SetKV(kKVctp,ctp);state->KinePtr()->SetKV(kKVphip,phi);
  double value=0,error=-1;int status=-1,evaluations=-1;const auto&ir=model->SubAlg("XSec-Integrator")->GetConfig();
  double wcut=ir.Exists("Wcut")?ir.GetDouble("Wcut"):-1.;int maxeval=ir.Exists("gsl-max-eval")?ir.GetInt("gsl-max-eval"):1000000;
  int wo=int(w),qo=int(q2),co=int(ctp);
  if(w!=wo||q2!=qo||ctp!=co)throw std::runtime_error("Noninteger orders");
  const auto wr=gauss(wo),qr=gauss(qo),cr=gauss(co);evaluations=0;status=0;
  const bool supported=dimension==7;
  if(!supported&&!cc)throw std::runtime_error("Literal native NC total geometry is undefined; use explicit supported-density profile");
  if(!supported){state->SetBit(kISkipProcessChk);state->SetBit(kISkipKinematicChk);}
  if(energy>=state->PhaseSpace().Threshold_SPP_iso()){
   auto limits=state->PhaseSpace().WLim_SPP_iso();double lo=limits.min,hi=limits.max;
   if(wcut>=lo)hi=std::min(hi,wcut);
   const auto& parent=model->GetConfig();double modelcut=parent.Exists("MK-WMax")?parent.GetDouble("MK-WMax"):-1;
   if(supported&&modelcut>=lo)hi=std::min(hi,modelcut);
   if(hi>lo){
    double vl=parent.Exists("MK-NonResBkg-VWmin")?parent.GetDouble("MK-NonResBkg-VWmin"):1.3;
    double vh=parent.Exists("MK-NonResBkg-VWmax")?parent.GetDouble("MK-NonResBkg-VWmax"):1.6;
    std::vector<double> edges={lo,hi,vl,vh};for(auto name:names)edges.push_back(utils::res::Mass(utils::res::FromString(name)));
    for(double& x:edges)x=std::min(hi,std::max(lo,x));std::sort(edges.begin(),edges.end());
    for(size_t panel=1;panel<edges.size();++panel){
     double a=edges[panel-1],b=edges[panel];if(b<=a)continue;
     for(auto wn:wr){double t=(wn.first+1)/2,W=a+(b-a)*(1-std::cos(M_PI*t))/2,jw=(b-a)*M_PI*std::sin(M_PI*t)*wn.second/4;state->KinePtr()->SetW(W);
      auto qlim=state->PhaseSpace().Q2Lim_W_SPP_iso();double sl=(!cc&&supported)?0:std::sqrt(qlim.min),sh=std::sqrt(qlim.max);
      for(auto qn:qr){double sq=sl+(sh-sl)*(qn.first+1)/2;state->KinePtr()->SetQ2(sq*sq);double jq=sq*(sh-sl)*qn.second;
       for(auto cn:cr){state->KinePtr()->SetKV(kKVctp,cn.first);double density=xs->XSec(state.get(),kPSWQ2ctpfE);value+=jw*jq*cn.second*density;++evaluations;}
      }
     }
     std::cout<<"MK native quadrature row "<<count<<" panel "<<panel<<'/'<<edges.size()-1<<" evaluations "<<evaluations<<'\n'<<std::flush;
    }
   }
  }
  if(!std::isfinite(value))status=1;
  auto wl=state->PhaseSpace().WLim_SPP_iso(),ql=state->PhaseSpace().Q2Lim_W_SPP_iso();
  out<<"{\"geometry_profile\":"<<quote(supported?"supported_density_analytic_NC_Q2min_zero":"native_CC_fresh_integrand")<<",\"orders\":["<<wo<<','<<qo<<','<<co<<"],\"value\":";if(std::isfinite(value))out<<value;else out<<"null";out<<",\"integration_error\":";if(error>=0&&std::isfinite(error))out<<error;else out<<"null";out<<",\"integration_status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"evaluation_cap\":"<<maxeval<<",\"valid_process\":"<<(xs->ValidProcess(state.get())?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(state.get())?"true":"false")<<",\"w_limits\":["<<wl.min<<','<<wl.max<<"],\"q2_limits\":["<<ql.min<<','<<ql.max<<"]}\n";
  if(++count%1000==0){out.flush();std::cout<<"MK2020 progress "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"MK2020 complete "<<count<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
