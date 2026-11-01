// Separate charged-lepton free/nuclear observer with actual laboratory/cut parameter export. Never calls the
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
 key("AM");number(out,model->fAM);key("MD");number(out,model->fMD);key("MEC");array(out,model->fMECcoef);key("MEC2009");array(out,model->fMEC2009coef);key("Afit");array(out,model->fAfitcoef);key("EMCalpha");array(out,model->fEMCalpha);key("EMCc");array(out,model->fEMCc);
 out<<"},\"free_parameters\":{\"BostedChristyFitEM-PM\":"<<model->fPM<<",\"BostedChristyFitEM-Wmin\":"<<model->fWmin<<",\"BostedChristyFitEM-Wmax\":"<<model->fWmax<<",\"BostedChristyFitEM-Q2min\":"<<model->fQ2min<<",\"BostedChristyFitEM-Q2max\":"<<model->fQ2max<<"},\"cross_section_constants\":{\"alpha\":"<<constants::kAem<<"},\"constants\":{\"microbarn\":"<<units::ub<<",\"angular_momenta\":";array(out,model->fAngRes);out<<"},\"resolved_xml\":{";first=true;
 for(auto name:{"CommonParam.xml","BostedChristyEMPXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"use_mec\":"<<(model->fUseMEC?"true":"false")<<",\"resolved_A_maps\":{";
 bool firstmap=true;auto amap=[&](const char*name,const std::map<int,double>&values){if(!firstmap)out<<',';firstmap=false;out<<quote(name)<<":{";bool firstentry=true;for(const auto&kv:values){if(!firstentry)out<<',';firstentry=false;out<<quote(std::to_string(kv.first))<<':'<<kv.second;}out<<'}';};
 amap("removal",model->fNucRmvE);amap("kf",model->fKFTable);amap("p18",model->fMEC2009p18);out<<"}}\n";
 auto select=[](const std::map<int,double>&values,int a){if(values.empty())throw std::runtime_error("Empty native A-map");auto it=values.lower_bound(a);if(it==values.end())--it;return it->second;};
 int a,z,hit,probe,mode;double e,w,q;size_t count=0;
 while(in>>a>>z>>hit>>probe>>e>>w>>q>>mode){
  if(a<1||z<0||z>a||(a==1&&z!=0&&z!=1)||(hit!=2212&&hit!=2112)||(std::abs(probe)!=11&&std::abs(probe)!=13&&std::abs(probe)!=15)||mode!=1)throw std::runtime_error("Explicit charged-lepton density selector required");
  if(!(std::isfinite(e)&&std::isfinite(w)&&std::isfinite(q)&&e>0&&w>0&&q>0))throw std::runtime_error("Finite positive kinematics required");
  const int target=1000000000+z*10000+a*10; // Explicit A/Z encoding, including A=1.
  std::unique_ptr<Interaction>state(Interaction::RESEM(target,hit,probe,e));
  state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q);
  const auto&tgt=state->InitState().Tgt();
  if(tgt.A()!=a||tgt.Z()!=z)throw std::runtime_error("Native target count mismatch");
  out<<"{\"value\":";number(out,model->XSec(state.get(),kPSWQ2fE));
  const double mi=state->InitState().Probe()->Mass(),ml=state->FSPrimLepton()->Mass(),mass=tgt.HitNucP4().M();
  const double ep=e-(w*w+q-mass*mass)/(2*mass),pi=std::sqrt(e*e-mi*mi),pf=std::sqrt(ep*ep-ml*ml);
  if(!(ep>ml&&e>mi))throw std::runtime_error("Noninvertible stationary projection");
  const double cosine=(2*e*ep-q-mi*mi-ml*ml)/(2*pi*pf);
  if(std::abs(cosine)>1)throw std::runtime_error("Outside physical projection cosine");
  out<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<ml<<",\"hit_mass\":"<<mass<<",\"eprime\":"<<ep<<",\"cosine\":"<<cosine
     <<",\"jacobian\":"<<utils::kinematics::Jacobian(state.get(),kPSWQ2fE,kPSTlctl)<<",\"projected_value\":";
  number(out,model->XSec(state.get(),kPSTlctl));

  out<<",\"actual_a\":"<<tgt.A()<<",\"actual_z\":"<<tgt.Z()<<",\"actual_hit\":"<<tgt.HitNucPdg()<<",\"probe_energy_rest\":"<<state->InitState().ProbeE(kRfHitNucRest)
     <<",\"valid_process\":"<<(model->ValidProcess(state.get())?"true":"false")<<",\"valid_kinematics\":"<<(model->ValidKinematics(state.get())?"true":"false")
     <<",\"selected_kf\":"<<select(model->fKFTable,a)<<",\"selected_removal\":"<<select(model->fNucRmvE,a)<<",\"selected_p18\":"<<select(model->fMEC2009p18,a)<<"}\n";
  out.flush();if(++count%100==0)std::cout<<"Bosted charged-lepton rows "<<count<<std::endl;
 }
 std::cout<<"Bosted charged-lepton completed "<<count<<std::endl;
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
