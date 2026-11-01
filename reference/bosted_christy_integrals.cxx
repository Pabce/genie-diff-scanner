// Independent supported-box observer: every ordinate calls native XSec. Never calls the
// native Integral: its owning source leaves fXSecIntegrator uninitialized.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <array>
#include <map>
#include <vector>
#include <algorithm>
#include <Math/Functor.h>
#include <Math/AdaptiveIntegratorMultiDim.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
// Inspection-only adapter exposes actual resolved dependency arrays and calls
// owning helper equations, without copying their numerical implementation.
#define private public
#include "Physics/Resonance/XSection/BostedChristyEMPXSec.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream&o,double x){if(std::isfinite(x))o<<x;else o<<"null";}
template<class T>void array(std::ostream&o,const T&xs){o<<'[';bool first=true;for(auto x:xs){if(!first)o<<',';first=false;number(o,x);}o<<']';}
template<size_t N,size_t K>void column(std::ostream&o,const std::array<std::array<double,K>,N>&xs,int k){o<<'[';for(size_t i=0;i<N;++i){if(i)o<<',';number(o,xs[i][k]);}o<<']';}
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
 if(argc<4)throw std::runtime_error("bosted_christy Fit|Default INPUT NEW_OUTPUT [KEY=VALUE]");
 std::string profile=argv[1];if(profile!="Fit"&&profile!="Default")throw std::runtime_error("Unknown named profile");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("EM");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();auto*config=pool->FindRegistry("genie::BostedChristyEMPXSec",profile);
 if(!config)throw std::runtime_error("Missing named registry");config->UnLock();config->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto eq=arg.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Override lacks value");
  std::string key=arg.substr(0,eq),value=arg.substr(eq+1);if(key.find("BostedChristy")!=0)throw std::runtime_error("Unexpected override");
  auto mark=key.rfind('#');if(mark!=std::string::npos){unsigned j=std::stoul(key.substr(mark+1));key=Algorithm::BuildParamVectKey(key.substr(0,mark),j);if(!config->Exists(key))throw std::runtime_error("Unknown vector cell");}
  if(key=="BostedChristyFitEM-UseMEC")config->Set(key,std::stoi(value)!=0);
  else{double v=std::stod(value);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");config->Set(key,v);}
 }
 config->RestoreItemLocks();config->Lock();
 auto*model=dynamic_cast<const BostedChristyEMPXSec*>(AlgFactory::Instance()->GetAlgorithm("genie::BostedChristyEMPXSec",profile));
 if(!model)throw std::runtime_error("Unavailable model");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"profile\":"<<quote(profile)<<",\"registry\":";registry(out,model->GetConfig());
 out<<",\"response_parameters\":{";bool first=true;auto key=[&](const std::string&k){if(!first)out<<',';first=false;out<<quote("BostedChristyFitEM-"+k)<<':';};
 key("MP");number(out,model->fMP);key("Mpi0");number(out,model->fMpi0);key("Meta");number(out,model->fMeta);
 key("PionBRp");column(out,model->fBRp,0);key("PionBRD");column(out,model->fBRD,0);key("EtaBR");column(out,model->fBRp,2);
 key("ResMass");array(out,model->fMassRes);key("ResWidth");array(out,model->fWidthRes);
 const char*pt[]={"ResAT0p","Resap","Resbp","Rescp"};const char*dt[]={"ResAT0D","ResaD","ResbD","RescD"};const char*pl[]={"ResAL0","Resd","Rese"};
 for(int k=0;k<4;++k){key(pt[k]);column(out,model->fRescoefTp,k);key(dt[k]);column(out,model->fRescoefTD,k);}
 for(int k=0;k<3;++k){key(pl[k]);column(out,model->fRescoefL,k);}
 key("NRXSecT1p");array(out,model->fNRcoefTp[0]);key("NRXSecT2p");array(out,model->fNRcoefTp[1]);
 key("NRXSecT1D");array(out,model->fNRcoefTD[0]);key("NRXSecT2D");array(out,model->fNRcoefTD[1]);key("NRXSecL");array(out,model->fNRcoefL);
 out<<"},\"free_parameters\":{\"BostedChristyFitEM-PM\":"<<model->fPM<<",\"BostedChristyFitEM-Wmin\":"<<model->fWmin<<",\"BostedChristyFitEM-Wmax\":"<<model->fWmax<<",\"BostedChristyFitEM-Q2min\":"<<model->fQ2min<<",\"BostedChristyFitEM-Q2max\":"<<model->fQ2max<<"},\"cross_section_constants\":{\"alpha\":"<<constants::kAem<<"},\"constants\":{\"microbarn\":"<<units::ub<<",\"angular_momenta\":";array(out,model->fAngRes);out<<"},\"resolved_xml\":{";first=true;
 for(auto name:{"CommonParam.xml","BostedChristyEMPXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int z,hit,probe,mode;double e,wl0,wh0,ql0,qh0,arg1,arg2;size_t count=0;
 while(in>>z>>hit>>probe>>e>>wl0>>wh0>>ql0>>qh0>>mode>>arg1>>arg2){
  if((z!=0&&z!=1)||(hit!=2212&&hit!=2112)||(probe!=11&&probe!=-11)||(mode!=0&&mode!=1)||!(e>0))throw std::runtime_error("Bad free selector");
  for(double v:{e,wl0,wh0,ql0,qh0,arg1,arg2})if(!std::isfinite(v))throw std::runtime_error("Nonfinite row");
  if(!(wl0*wl0>1.155&&wl0>model->fMP+model->fMpi0&&wh0>=wl0&&ql0>0&&qh0>=ql0))throw std::runtime_error("Unsupported free box");
  std::unique_ptr<Interaction>s(Interaction::RESEM(1000000010+z*10000,hit,probe,e));
  const double lo=std::max(wl0,model->fWmin),hi=std::min(wh0,model->fWmax),ql=std::max(ql0,model->fQ2min),qh=std::min(qh0,model->fQ2max);
  bool nonempty=hi>lo&&qh>ql;if(nonempty&&!(e>(hi*hi-model->fPM*model->fPM+qh)/(2*model->fPM)))throw std::runtime_error("Nonpositive internal outgoing energy in box");
  std::vector<double>edges={lo,hi};if(nonempty){for(double v:{model->fMP+model->fMeta,model->fMP+2*model->fMpi0})if(v>lo&&v<hi)edges.push_back(v);
   for(double v:model->fMassRes)if(v>lo&&v<hi)edges.push_back(v);std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());}
  unsigned long long calls=0;int status=0;long double total=0.;double error=0.;
  auto density=[&](double w,double q){s->KinePtr()->SetW(w);s->KinePtr()->SetQ2(q);++calls;double v=model->XSec(s.get(),kPSWQ2fE);if(!std::isfinite(v))throw std::runtime_error("Undefined native ordinate");return v;};
  out<<"{\"profile\":"<<quote(mode==0?"native_XSec_supported_box_Gaussian":"native_XSec_supported_box_adaptive")<<",\"panels\":[";bool first=true;
  if(nonempty){
   if(mode==0){if(arg1!=int(arg1)||arg2!=int(arg2))throw std::runtime_error("Integer Gaussian orders required");auto wrule=gauss(int(arg1)),qrule=gauss(int(arg2));double logq=std::log(qh/ql);
    for(size_t k=1;k<edges.size();++k){const double width=edges[k]-edges[k-1];long double sum=0.;
     for(auto wn:wrule){double w=edges[k-1]+width*wn.first*wn.first;for(auto qn:qrule){double q=ql*std::exp(logq*qn.first);sum+=(long double)density(w,q)*2*width*wn.first*wn.second*q*logq*qn.second;}}
     total+=sum;if(!first)out<<',';first=false;out<<"{\"low\":"<<edges[k-1]<<",\"high\":"<<edges[k]<<",\"value\":"<<(double)sum<<"}";
    }
   }else{if(!(arg1>0)||arg2<1000||arg2!=int(arg2))throw std::runtime_error("Positive adaptive tolerance and integer cap required");
    const unsigned panelcap=std::max(1000,int(arg2)/(int(edges.size())-1));const double scale=1e-5;
    for(size_t k=1;k<edges.size();++k){ROOT::Math::Functor fn([&](const double*x){return density(x[0],x[1])/scale;},2);
     ROOT::Math::AdaptiveIntegratorMultiDim ig(fn,1e-12,arg1,panelcap);ig.SetMinPts(200);double lower[2]={edges[k-1],ql},upper[2]={edges[k],qh};double value=ig.Integral(lower,upper)*scale;
     total+=value;error+=ig.Error()*scale;status=std::max(status,ig.Status());if(ig.NEval()>=int(panelcap))status=std::max(status,4);
     if(!first)out<<',';first=false;out<<"{\"low\":"<<edges[k-1]<<",\"high\":"<<edges[k]<<",\"value\":"<<value<<",\"error\":"<<ig.Error()*scale<<",\"status\":"<<ig.Status()<<",\"evaluations\":"<<ig.NEval()<<",\"cap\":"<<panelcap<<"}";
     out.flush();std::cout<<"Bosted supported-box adaptive panel "<<k<<'/'<<edges.size()-1<<", native calls "<<calls<<std::endl;
    }
   }
  }
  out<<"],\"value\":";number(out,(double)total);out<<",\"error\":";if(mode==0)out<<"null";else number(out,error);
  out<<",\"status\":"<<status<<",\"native_xsec_calls\":"<<calls<<",\"actual_a\":"<<s->InitState().Tgt().A()<<",\"actual_z\":"<<s->InitState().Tgt().Z()<<",\"mode\":"<<mode<<",\"requested_arg1\":"<<arg1<<",\"requested_arg2\":"<<arg2<<",\"active_bounds\":["<<lo<<','<<hi<<','<<ql<<','<<qh<<"],\"measure\":\"user_box_dW_dQ2\"}\n";
  out.flush();std::cout<<"Bosted supported box completed row "<<++count<<", native calls "<<calls<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
