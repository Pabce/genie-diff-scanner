// Separate free-target observer with actual laboratory/cut parameter export. Never calls the
// native Integral: its owning source leaves fXSecIntegrator uninitialized.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <array>
#include <map>
#include <vector>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/KineUtils.h"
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
 int a,z,hit,probe,mode;double e,w,q;size_t count=0;
 while(in>>a>>z>>hit>>probe>>e>>w>>q>>mode){
  if(a<1||z<0||z>a||(hit!=2212&&hit!=2112)||mode<0||mode>1)throw std::runtime_error("Invalid selector");
  // Explicit ion encoding preserves the actual A/Z used by this fit.
  const int target=1000000000+z*10000+a*10;std::unique_ptr<Interaction>s(Interaction::RESEM(target,hit,probe,e));
  s->KinePtr()->SetW(w);s->KinePtr()->SetQ2(q);
  out<<"{\"responses\":[";number(out,model->sigmaR(0,q,w,false));out<<',';number(out,model->sigmaR(1,q,w,false));out<<',';number(out,model->sigmaR(0,q,w,true));out<<',';
  number(out,model->sigmaNR(0,q,w,false));out<<',';number(out,model->sigmaNR(1,q,w,false));out<<',';number(out,model->sigmaNR(0,q,w,true));out<<']';
  if(mode==1){if(a<2&&w*w<=1.155)throw std::runtime_error("Native free low-W uninitialized domain excluded");out<<",\"value\":";number(out,model->XSec(s.get(),kPSWQ2fE));}
  const double mi=s->InitState().Probe()->Mass(),ml=s->FSPrimLepton()->Mass(),mass=s->InitState().Tgt().HitNucP4().M();
  const double ep=e-(w*w+q-mass*mass)/(2*mass),pi=std::sqrt(e*e-mi*mi),pf=std::sqrt(ep*ep-ml*ml);
  if(!(ep>ml&&e>mi))throw std::runtime_error("Noninvertible projection");
  out<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<ml<<",\"hit_mass\":"<<mass<<",\"eprime\":"<<ep<<",\"cosine\":"<<(2*e*ep-q-mi*mi-ml*ml)/(2*pi*pf)<<",\"jacobian\":"<<utils::kinematics::Jacobian(s.get(),kPSWQ2fE,kPSTlctl)<<",\"projected_value\":";number(out,model->XSec(s.get(),kPSTlctl));
  out<<",\"actual_a\":"<<s->InitState().Tgt().A()<<",\"actual_z\":"<<s->InitState().Tgt().Z()<<",\"valid_process\":"<<(model->ValidProcess(s.get())?"true":"false")<<",\"valid_kinematics\":"<<(model->ValidKinematics(s.get())?"true":"false")<<"}\n";
  if(++count%100==0){out.flush();std::cout<<"Bosted-Christy rows "<<count<<std::endl;}
 }
 if(!in.eof())throw std::runtime_error("Incomplete input");std::cout<<"Bosted-Christy completed "<<count<<" rows"<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
