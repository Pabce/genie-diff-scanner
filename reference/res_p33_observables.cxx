// Independent stationary projection and supported-box P33 native observer.
// Generic RESXSec full total is deliberately not substituted by this finite box.
// Source physics remains in the linked GENIE library, unchanged.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include <algorithm>
#include <vector>
#include <TLorentzVector.h>
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/Utils/KineUtils.h"
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream& out,double x){if(std::isfinite(x))out<<x;else out<<"null";}
// Independent Newton solve of Legendre roots; no Python/JAX quadrature input.
std::vector<std::pair<double,double>> gauss(int n){
 if(n<2||n>256)throw std::runtime_error("Rule order outside2..256");
 std::vector<std::pair<double,double>> result;
 for(int i=1;i<=n;++i){double z=std::cos(M_PI*(i-.25)/(n+.5)),der=0.;
  for(int it=0;it<100;++it){double p=1.,old=0.;for(int k=1;k<=n;++k){double v=((2*k-1)*z*p-(k-1)*old)/k;old=p;p=v;}der=n*(z*p-old)/(z*z-1);double next=z-p/der;if(std::abs(next-z)<2e-16){z=next;break;}z=next;}
  double p=1.,old=0.;for(int k=1;k<=n;++k){double v=((2*k-1)*z*p-(k-1)*old)/k;old=p;p=v;}der=n*(z*p-old)/(z*z-1);
  result.push_back({(z+1)/2,1/((1-z*z)*der*der)});
 }return result;
}
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("res_p33_observables Default|ExplicitRESIntegrator|ExplicitNoLegacyChild INPUT NEW_OUTPUT [KEY=VALUE]");
 const std::string profile=argv[1];if(profile!="Default"&&profile!="ExplicitRESIntegrator"&&profile!="ExplicitNoLegacyChild")throw std::runtime_error("Unknown profile");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();auto*config=pool->FindRegistry("genie::P33PaschosLalakulichPXSec","Default");
 if(!config)throw std::runtime_error("Missing default registry");config->UnLock();config->InhibitItemLocks();
 if(profile!="Default"){
  config->Set("FermiConstant",pool->CommonList("Param","WeakInt")->GetDouble("FermiConstant"));
  config->Set("XSec-Integrator",RgAlg("genie::RESXSec","Default"));
 }
 // This legacy child is factory-instantiated despite being unused by XSec.
 // Deleting it defines a diagnostic completion, never advertised Default.
 if(profile=="ExplicitNoLegacyChild"&&!config->DeleteEntry("BaryonResData"))throw std::runtime_error("Expected unresolved legacy child");
 const std::set<std::string> numeric={"FermiConstant","RES-Ma","RES-Mv","CabibboAngle"};
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto pos=arg.rfind('=');if(pos==std::string::npos)throw std::runtime_error("Override lacks value");
  auto key=arg.substr(0,pos),value=arg.substr(pos+1);
  if(numeric.count(key)){double v=std::stod(value);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");config->Set(key,v);}
  else if(key=="TurnOnPauliSuppr")config->Set(key,std::stoi(value)!=0);
  else if(key=="running-gamma")config->Set(key,value);
  else throw std::runtime_error("Unknown override");
 }
 config->RestoreItemLocks();config->Lock();
 const auto*model=AlgFactory::Instance()->GetAlgorithm("genie::P33PaschosLalakulichPXSec","Default");
 const auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);if(!xs)throw std::runtime_error("Missing model");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"profile\":"<<quote(profile)<<",\"registry\":";registry(out,model->GetConfig());
 out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"muon_mass\":"<<constants::kMuonMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"resonance_mass\":"<<utils::res::Mass(kP33_1232)<<",\"resonance_width\":"<<utils::res::Width(kP33_1232)<<",\"fermi_momentum\":0.16,\"small_number\":"<<controls::kASmallNum<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"photon_test\":"<<constants::kPhotontest<<"},\"masses\":{";
 bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"resolved_xml\":{";first=true;for(auto name:{"CommonParam.xml","P33PaschosLalakulichPXSec.xml","RESXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int a,z,hit,probe,current,mode,wo,qo,assume;double e,x0,x1,x2,x3;unsigned count=0;
 while(in>>a>>z>>hit>>probe>>current>>e>>mode>>x0>>x1>>x2>>x3>>wo>>qo>>assume){
  if(a<1||z<0||z>a||(hit!=2212&&hit!=2112)||(current!=0&&current!=1)||(mode!=0&&mode!=1)||(assume!=0&&assume!=1)||!(e>0))throw std::runtime_error("Bad interaction selector");
  const int target=a==1?hit:1000000000+z*10000+a*10;
  std::unique_ptr<Interaction>s(Interaction::RESCC(target,hit,probe,e));if(current==1)s->SetProcInfo(ProcessInfo(kScResonant,kIntWeakNC));
  s->ExclTagPtr()->SetResonance(kP33_1232);if(assume)s->SetBit(kIAssumeFreeNucleon);
  const auto&t=s->InitState().Tgt();const int centers=assume?1:(hit==2212?t.Z():t.N());
  const double m=t.HitNucMass(),ml=s->FSPrimLepton()->Mass();
  out<<"{\"mode\":"<<mode<<",\"species_count\":"<<centers<<",\"assume_free\":"<<(assume?"true":"false");
  if(mode==0){
   const double w=x0,q=x1,nu=(w*w+q-m*m)/(2*m),qz=(q+2*e*nu+ml*ml)/(2*e),qx=std::sqrt(q+nu*nu-qz*qz);
   TLorentzVector incoming(0,0,e,e),outgoing(-qx,0,e-qz,e-nu);
   s->KinePtr()->SetW(w);s->KinePtr()->SetQ2(q);
   const double value=xs->XSec(s.get(),kPSTlctl),raw=xs->XSec(s.get(),kPSWQ2fE);
   out<<",\"eprime\":";number(out,outgoing.E());out<<",\"cosine\":";number(out,incoming.Vect().Dot(outgoing.Vect())/(incoming.P()*outgoing.P()));
   out<<",\"jacobian\":";number(out,utils::kinematics::Jacobian(s.get(),kPSWQ2fE,kPSTlctl));
   out<<",\"value\":";number(out,value);out<<",\"wq2_density\":";number(out,raw);
   out<<",\"valid_kinematics\":"<<(xs->ValidKinematics(s.get())?"true":"false");
  }else{
   if(!std::isfinite(x0)||!std::isfinite(x1)||!std::isfinite(x2)||!std::isfinite(x3)||x0<m+constants::kPionMass||x1<x0||x2<0||x3<x2)throw std::runtime_error("Unsupported charged-threshold box");
   auto wrule=gauss(wo),qrule=gauss(qo);auto wl=s->PhaseSpace().WLim();
   double lo=std::max(x0,wl.min),hi=std::min(x1,wl.max);std::vector<double> ws={lo,hi};const double mr=utils::res::Mass(kP33_1232);
   if(mr>lo&&mr<hi)ws.push_back(mr);
   // Independent inversion of the fixed-Q2 lepton angular boundary.
   for(double q:{std::max(x2,controls::kMinQ2Limit),x3}){double d=q+ml*ml;if(d<=0)continue;
    double ep=d/(4*e)+e*ml*ml/d,w2=m*m+2*m*(e-ep)-q;
    if(w2>0){double cut=std::sqrt(w2);if(cut>lo&&cut<hi)ws.push_back(cut);}
   }
   std::sort(ws.begin(),ws.end());
   long double total=0.;unsigned long long neval=0;
   if(s->PhaseSpace().IsAboveThreshold()&&hi>lo&&x3>x2)for(size_t j=1;j<ws.size();++j)for(auto wn:wrule){
    double dw=ws[j]-ws[j-1],w=ws[j-1]+dw*wn.first;s->KinePtr()->SetW(w);auto qr=s->PhaseSpace().Q2Lim_W();
    double low=std::max(qr.min,x2),high=std::min(qr.max,x3);if(!(high>low&&low>0))continue;
    std::vector<double> qs={low,high};
    if(model->GetConfig().GetBool("TurnOnPauliSuppr")){
     const double k=std::sqrt((w*w-std::pow(m+constants::kPionMass,2))*(w*w-std::pow(m-constants::kPionMass,2)))/(2*w);
     for(double rhs:{.32-k,.32+k}){double q=-(w*w+m*m)+2*w*std::sqrt(m*m+rhs*rhs);if(rhs>=0&&q>low&&q<high)qs.push_back(q);}
    }
    std::sort(qs.begin(),qs.end());
    for(size_t k=1;k<qs.size();++k){double width=std::log(qs[k]/qs[k-1]);if(!(width>0))continue;
     for(auto qn:qrule){double q=qs[k-1]*std::exp(width*qn.first);s->KinePtr()->SetQ2(q);
      total+=(long double)xs->XSec(s.get(),kPSWQ2fE)*dw*wn.second*q*width*qn.second;++neval;}
    }
   }
   out<<",\"value\":";number(out,(double)total);out<<",\"evaluations\":"<<neval<<",\"orders\":["<<wo<<','<<qo<<"],\"error\":null,\"measure\":\"user_box_dW_dQ2\"";
  }
  out<<"}\n";out.flush();std::cout<<"P33 observable row "<<++count<<std::endl;
 }
 if(!in.eof())throw std::runtime_error("Incomplete input row");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
