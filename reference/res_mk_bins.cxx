// Native-density finite outgoing-lepton bins with independent mean-mass geometry.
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
 if(argc<4)throw std::runtime_error("usage: res_mk_bins NoPauliBlock|Default INPUT OUTPUT [KEY=VALUE ...]");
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

 int channel,probe,order;double energy,elo_input,ehi_input,clo_input,chi_input;size_t count=0;
 while(in>>channel>>probe>>energy>>elo_input>>ehi_input>>clo_input>>chi_input>>order){
  if(channel<1||channel>14||!(energy>0)||elo_input<0||ehi_input<elo_input||clo_input<-1||chi_input>1||chi_input<clo_input)throw std::runtime_error("Invalid bin");
  auto ch=static_cast<SppChannel_t>(channel);bool cc=channel<=3||(channel>=8&&channel<=10);int hit=SppChannel::InitStateNucleon(ch),nuc=SppChannel::FinStateNucleon(ch),pion=SppChannel::FinStatePion(ch);
  std::unique_ptr<Interaction> state(cc?Interaction::RESCC(hit==2212?1000010010:1000000010,hit,probe,energy):Interaction::RESNC(hit==2212?1000010010:1000000010,hit,probe,energy));
  state->ProcInfoPtr()->Set(kScSinglePion,cc?kIntWeakCC:kIntWeakNC);state->SetBit(kIAssumeFreeNucleon);state->ExclTagPtr()->SetNNucleons(nuc==2212,nuc==2112);state->ExclTagPtr()->SetNPions(pion==211,pion==111,pion==-211);
  const double mass=(PDGLibrary::Instance()->Find(2212)->Mass()+PDGLibrary::Instance()->Find(2112)->Mass())/2,mf=state->FSPrimLepton()->Mass();
  const auto rule=gauss(order);double value=0;size_t evaluations=0;double el=std::max(elo_input,mf),eh=std::min(ehi_input,energy);
  if(energy>state->PhaseSpace().Threshold_SPP_iso()&&eh>el&&chi_input>clo_input){
   auto wl=state->PhaseSpace().WLim_SPP_iso();const auto&par=model->GetConfig();double cap=par.Exists("MK-WMax")?par.GetDouble("MK-WMax"):-1;
   if(cap>=wl.min)wl.max=std::min(wl.max,cap);
   double vl=par.Exists("MK-NonResBkg-VWmin")?par.GetDouble("MK-NonResBkg-VWmin"):1.3,vh=par.Exists("MK-NonResBkg-VWmax")?par.GetDouble("MK-NonResBkg-VWmax"):1.6;
   std::vector<double> ws={wl.min,wl.max,vl,vh};for(auto name:names)ws.push_back(utils::res::Mass(utils::res::FromString(name)));for(double&x:ws)x=std::max(wl.min,std::min(wl.max,x));
   // A Eprime-D = B sqrt(Eprime²-m_l²). Keep both physical roots.
   std::vector<double> ee={el,eh};
   for(double W:ws)for(double cosine:{clo_input,chi_input}){
    double A=mass+energy,B=energy*cosine,D=(mass*mass+2*mass*energy+mf*mf-W*W)/2,Z=A*A-B*B,rad=D*D-Z*mf*mf;
    if(mf==0){double root=D/(A-B);if(root>=0)ee.push_back(std::min(eh,std::max(el,root)));}
    else if(rad>=0){
     for(int sign:{-1,1}){if(B==0&&sign<0)continue;double root=(A*D+sign*B*std::sqrt(rad))/Z;if(root>=mf&&(A*root-D)*B>=0)ee.push_back(std::min(eh,std::max(el,root)));}
    }
   }
   std::sort(ee.begin(),ee.end());
   for(size_t panel=1;panel<ee.size();++panel){double ea=ee[panel-1],eb=ee[panel];if(eb<=ea)continue;
    for(auto en:rule){double et=(en.first+1)/2,ep=ea+(eb-ea)*(1-std::cos(M_PI*et))/2,jep=(eb-ea)*M_PI*std::sin(M_PI*et)*en.second/4,momentum=std::sqrt(ep*ep-mf*mf);
     auto costh=[&](double W){return (W*W-(mass*mass+2*mass*(energy-ep)-2*energy*ep+mf*mf))/(2*energy*momentum);};
     double low=std::max(clo_input,costh(wl.min)),high=std::min(chi_input,costh(wl.max));if(high<=low)continue;
     std::vector<double> ce={low,high};for(double W:ws)ce.push_back(std::min(high,std::max(low,costh(W))));std::sort(ce.begin(),ce.end());
     for(size_t cp=1;cp<ce.size();++cp){double ca=ce[cp-1],cb=ce[cp];if(cb<=ca)continue;
      for(auto cn:rule){double ct=(cn.first+1)/2,cosine=ca+(cb-ca)*(1-std::cos(M_PI*ct))/2,jc=(cb-ca)*M_PI*std::sin(M_PI*ct)*cn.second/4;
       double Q2=2*energy*(ep-momentum*cosine)-mf*mf,W=std::sqrt(mass*mass+2*mass*(energy-ep)-Q2),jacobian=2*mass*energy*momentum/W;state->KinePtr()->SetW(W);state->KinePtr()->SetQ2(Q2);
       for(auto pn:rule){state->KinePtr()->SetKV(kKVctp,pn.first);value+=jep*jc*pn.second*jacobian*xs->XSec(state.get(),kPSWQ2ctpfE);++evaluations;}
      }
     }
    }
    std::cout<<"MK native bin row "<<count<<" energy panel "<<panel<<'/'<<ee.size()-1<<" evaluations "<<evaluations<<'\n'<<std::flush;
   }
  }
  out<<"{\"value\":";if(std::isfinite(value))out<<value;else out<<"null";out<<",\"evaluations\":"<<evaluations<<",\"order\":"<<order<<",\"finite\":"<<(std::isfinite(value)?"true":"false")<<",\"final_mass\":"<<mf<<",\"mean_mass\":"<<mass<<",\"integrator_Wcut_applied\":false}\n";out.flush();++count;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"MK2020 complete "<<count<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
