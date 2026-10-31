// Development-only fresh-configuration Nieves MEC oracle; GENIE is read-only.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/XclsTag.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/ParticleData/BaryonResonance.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/Multinucleon/XSection/MECUtils.h"
#include "Physics/Common/XSecScaleI.h"
#include "Physics/Common/QvalueShifter.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("usage: mec_nieves OVERRIDES POINTS NEW_OUTPUT");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("MEC");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();const bool generic=std::string(argv[1])=="Nieves";std::vector<std::string> lines;
 if(generic){for(int i=4;i<argc;++i){std::string arg=argv[i];auto equal=arg.rfind('=');for(auto tag:{"=alg:","=string:","=int:"}){auto tagged=arg.find(tag);if(tagged!=std::string::npos){equal=tagged;break;}}auto scope=arg.find("::");if(equal==std::string::npos||scope==std::string::npos||scope>equal)throw std::runtime_error("Bad generic override");
  std::string consumer=arg.substr(0,scope),key=arg.substr(scope+2,equal-scope-2),value=arg.substr(equal+1),type="double";
  for(auto tag:{"alg:","string:","int:"})if(value.rfind(tag,0)==0){type=std::string(tag).substr(0,std::string(tag).size()-1);value=value.substr(std::string(tag).size());break;}
  if(key.rfind("NMECScaleVsW",0)==0)type="int";
  lines.push_back(consumer+'\t'+key+'\t'+type+'\t'+value);
 }}else{std::ifstream changes(argv[1]);std::string line;if(!changes)throw std::runtime_error("Missing override file");while(std::getline(changes,line))lines.push_back(line);}
 for(const auto&line:lines){
  if(line.empty())continue;std::istringstream input(line);std::string consumer,key,type,value;
  if(!std::getline(input,consumer,'\t')||!std::getline(input,key,'\t')||!std::getline(input,type,'\t')||!std::getline(input,value))throw std::runtime_error("Bad override");
  Registry*r=nullptr;
  if(consumer=="model")r=pool->FindRegistry("genie::NievesSimoVacasMECPXSec2016","Default");
  else if(consumer=="tensor")r=pool->FindRegistry("genie::NievesMECHadronTensorModel","Default");
  else if(consumer=="shifter")r=pool->FindRegistry("genie::QvalueShifter","Default");
  else if(consumer=="scaler")r=pool->FindRegistry("genie::MECScaleVsW","Default");
  else throw std::runtime_error("Unknown consumer");
  if(!r)throw std::runtime_error("Missing registry");r->UnLock();r->InhibitItemLocks();
  if(type=="double")r->Set(key,std::stod(value));else if(type=="int")r->Set(key,std::stoi(value));else if(type=="string")r->Set(key,value);
  else if(type=="alg"){auto slash=value.find('/');if(slash==std::string::npos)throw std::runtime_error("Invalid algorithm");r->Set(key,RgAlg(value.substr(0,slash),value.substr(slash+1)));}
  else throw std::runtime_error("Unsupported type");r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::NievesSimoVacasMECPXSec2016","Default");auto*model=dynamic_cast<const XSecAlgorithmI*>(alg);if(!model)throw std::runtime_error("Missing model");
 const auto*scaler=alg->GetConfig().Exists("MECScaleAlg")?dynamic_cast<const XSecScaleI*>(alg->SubAlg("MECScaleAlg")):nullptr;
 const auto*shifter=alg->GetConfig().Exists("QvalueShifterAlg")?dynamic_cast<const QvalueShifter*>(alg->SubAlg("QvalueShifterAlg")):nullptr;
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in)throw std::runtime_error("Missing points");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::NievesSimoVacasMECPXSec2016\",\"registry\":";registry(out,alg->GetConfig());
 out<<",\"tensor_registry\":";registry(out,alg->SubAlg("HadronTensorAlg")->GetConfig());
 out<<",\"integrator_registry\":";registry(out,alg->SubAlg("NumericalIntegrationAlg")->GetConfig());
 if(scaler){out<<",\"scaler_registry\":";registry(out,scaler->GetConfig());}if(shifter){out<<",\"shifter_registry\":";registry(out,shifter->GetConfig());}
 out<<",\"gf\":"<<constants::kGF<<",\"resolved_common_param\":"<<quote(utils::xml::GetXMLFilePath("CommonParam.xml"))<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","NievesSimoVacasMECPXSec2016.xml","NievesMECHadronTensorModel.xml","MECScaleVsW.xml","QvalueShifter.xml","MECXSec.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,probe,coord;std::string current,channel;double energy,x,y,weight,sum=0;size_t count=0;
 while(in>>target>>probe>>current>>channel>>energy>>x>>y>>weight>>coord){
  const bool pn=(channel=="pn"||channel=="delta_pn"),delta=(channel=="delta"||channel=="delta_pn");
  if(channel!="inclusive"&&!pn&&!delta)throw std::runtime_error("Bad channel");
  if(current!="CC"&&current!="NC")throw std::runtime_error("Bad current");
  std::unique_ptr<Interaction>state(current=="CC"?Interaction::MECCC(target,pn?kPdgClusterNP:0,probe,energy):Interaction::MECNC(target,pn?kPdgClusterNP:0,probe,energy));
  if(delta)state->ExclTagPtr()->SetResonance(kP33_1232);
  const double mi=state->InitState().Probe()->Mass(),mf=state->FSPrimLepton()->Mass();
  state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,std::sqrt(std::max(0.,energy*energy-mi*mi)),energy));
  double tl=x,cosine=y,jac=1,q0=-999,q3=-999,value=0;bool allowed=true;
  if(coord==1)allowed=utils::mec::GetTmuCostFromq0q3(x,y,energy,mf,tl,cosine,jac)==0;else if(coord!=0)throw std::runtime_error("Bad coordinate");
  if(allowed){utils::mec::Getq0q3FromTlCostl(tl,cosine,energy,mf,q0,q3);state->KinePtr()->SetKV(kKVTl,tl);state->KinePtr()->SetKV(kKVctl,cosine);state->KinePtr()->SetKV(kKVQ0,q0);state->KinePtr()->SetKV(kKVQ3,q3);value=model->XSec(state.get(),kPSTlctl);}
  if(!std::isfinite(value))throw std::runtime_error("Native nonfinite result");sum+=weight*jac*value;
  out<<"{\"target\":"<<target<<",\"probe\":"<<probe<<",\"current\":"<<quote(current)<<",\"channel\":"<<quote(channel)<<",\"energy\":"<<energy<<",\"input_x\":"<<x<<",\"input_y\":"<<y<<",\"coordinate\":"<<coord<<",\"kinetic\":"<<tl<<",\"cosine\":"<<cosine<<",\"q0\":"<<q0<<",\"q3\":"<<q3<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"target_q_value\":"<<utils::mec::Qvalue(target,probe)<<",\"value\":"<<value<<",\"jacobian\":"<<jac<<",\"weight\":"<<weight<<",\"conversion_allowed\":"<<(allowed?"true":"false")<<",\"optional_scale\":"<<(scaler&&allowed?scaler->GetScaling(*state):1.)<<",\"optional_qshift\":"<<(shifter?shifter->Shift(state->InitState().Tgt()):0.)<<"}\n";
  if(++count%250==0){out.flush();std::cout<<"Nieves native progress "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");if(!generic)out<<"{\"weighted_integral\":"<<sum<<",\"points\":"<<count<<"}\n";std::cout<<"Nieves native complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
