// Development-only fresh-process SuSAv2 QE observer. All values call GENIE.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <map>
#include <set>
#include <sstream>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#define private public
#include "Framework/Algorithm/AlgConfigPool.h"
#undef private
#include "Framework/Conventions/Constants.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpaceCuts.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/Multinucleon/XSection/MECUtils.h"
#include "Physics/Common/QvalueShifter.h"
#define private public
#include "Physics/NuclearState/FermiMomentumTablePool.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("qel_susav2_general CONFIG INPUT NEW_OUTPUT [consumer:key=value]");
 const std::string config=argv[1];
 if(config!="SuSAv2"&&config!="Default")throw std::runtime_error("Initial observer only named SuSAv2 or failed Default diagnostic");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("QE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();std::map<int,double>kf_overrides;bool optional_kinematics_added=false;
 for(int i=4;i<argc;++i){std::string token=argv[i];auto eq=token.rfind('=');auto colon=token.find(':');
  if(eq==std::string::npos||colon==std::string::npos||colon>eq)throw std::runtime_error("Malformed scoped override");
  std::string consumer=token.substr(0,colon),key=token.substr(colon+1,eq-colon-1),value=token.substr(eq+1);
  if(consumer=="cut"){if(key!="EM-Q2-min")throw std::runtime_error("Unknown cut");const double x=std::stod(value);if(!std::isfinite(x)||x<=0)throw std::runtime_error("Invalid EM-Q2-min");auto*r=pool->CommonList("Param","Kinematics");if(!r){r=new Registry("Kinematics",false);pool->fRegistryPool.emplace("CommonParamList/Kinematics",r);pool->fConfigKeyList.push_back("CommonParamList/Kinematics");optional_kinematics_added=true;}r->UnLock();r->InhibitItemLocks();r->Set(key,x);r->RestoreItemLocks();r->Lock();continue;}
  if(consumer=="kf"){kf_overrides[std::stoi(key)]=std::stod(value);continue;}
  Registry*r=nullptr;
  if(consumer=="model")r=pool->FindRegistry("genie::SuSAv2QELPXSec",config);
  else if(consumer=="ckm")r=pool->CommonList("Param","CKM");
  else if(consumer=="shifter")r=pool->FindRegistry("genie::QvalueShifter","Default");
  else throw std::runtime_error("Unknown consumer");
  if(!r)throw std::runtime_error("Missing concrete registry");
  r->UnLock();r->InhibitItemLocks();
  if(key=="QvalueShifterAlg"){if(value!="genie::QvalueShifter/Default")throw std::runtime_error("Unknown shifter");r->Set(key,RgAlg("genie::QvalueShifter","Default"));}
  else if(key=="FermiMomentumTable")r->Set(key,value);
  else if(key=="Model-Config"||key=="Blend-Mode")r->Set(key,std::stoi(value));
  else if(key.rfind("RFG-NucRemovalE@Pdg=",0)==0||key.rfind("QvalueShift",0)==0||key.rfind("QEL-",0)==0||key=="CKM-Vud"||r->Exists(key))r->Set(key,std::stod(value));
  else throw std::runtime_error("Unknown continuous key");
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::SuSAv2QELPXSec",config);auto*model=dynamic_cast<const XSecAlgorithmI*>(alg);if(!model)throw std::runtime_error("Missing QE algorithm");
 const std::string table_name=alg->GetConfig().GetString("FermiMomentumTable");
 auto*table_pool=FermiMomentumTablePool::Instance();if(!table_pool->fKFSets.count(table_name))throw std::runtime_error("Unknown requested kF table; native fallback excluded");
 const auto*kft=table_pool->GetTable(table_name);if(!kft)throw std::runtime_error("Missing kF table");
 for(auto [ion,value]:kf_overrides){if(!std::isfinite(value)||value<=0)throw std::runtime_error("Invalid kF override");auto*mutable_table=const_cast<FermiMomentumTable*>(kft);auto entry=mutable_table->fKFSets.find(ion);if(entry==mutable_table->fKFSets.end())throw std::runtime_error("Override requires an existing table entry");entry->second.p=value;}
 auto*shifter=alg->GetConfig().Exists("QvalueShifterAlg")?dynamic_cast<const QvalueShifter*>(alg->SubAlg("QvalueShifterAlg")):nullptr;
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::SuSAv2QELPXSec\",\"config\":"<<quote(config)<<",\"registry\":";registry(out,alg->GetConfig());
 out<<",\"optional_kinematics_added\":"<<(optional_kinematics_added?"true":"false")<<",\"kinematics_registry\":";if(auto*r=pool->FindRegistry("CommonParamList/Kinematics"))registry(out,*r);else out<<"null";
 out<<",\"tensor_registry\":";registry(out,alg->SubAlg("HadronTensorAlg")->GetConfig());
 out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"ckm_registry\":";registry(out,*pool->CommonList("Param","CKM"));
 if(shifter){out<<",\"shifter_registry\":";registry(out,shifter->GetConfig());}
 out<<",\"alpha\":"<<constants::kAem<<",\"gf\":"<<constants::kGF<<",\"em_q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<",\"kf_table\":"<<quote(table_name)<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","SuSAv2QELPXSec.xml","SuSAv2QELHadronTensorModel.xml","FermiMomentumTables.xml","MECXSec.xml","QvalueShifter.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int target,probe,hit;double energy,tl,cosine;size_t count=0;
 while(in>>target>>probe>>hit>>energy>>tl>>cosine){
  if(!std::isfinite(energy)||!std::isfinite(tl)||!std::isfinite(cosine)||energy<=0)throw std::runtime_error("Invalid row");
  const int ap=std::abs(probe);bool em=ap==11||ap==13||ap==15;if(!em&&ap!=12&&ap!=14&&ap!=16)throw std::runtime_error("Unsupported probe");
  std::unique_ptr<Interaction>state(em?Interaction::QELEM(target,hit,probe,energy):Interaction::QELCC(target,hit,probe,energy));
  const double mi=state->InitState().Probe()->Mass(),mf=state->FSPrimLepton()->Mass();state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,std::sqrt(std::max(0.,energy*energy-mi*mi)),energy));
  double q0,q3;utils::mec::Getq0q3FromTlCostl(tl,cosine,energy,mf,q0,q3);
  state->KinePtr()->SetKV(kKVTl,tl);state->KinePtr()->SetKV(kKVctl,cosine);state->KinePtr()->SetKV(kKVQ0,q0);state->KinePtr()->SetKV(kKVQ3,q3);
  bool valid=model->ValidProcess(state.get());double value=model->XSec(state.get(),kPSTlctl);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native QE density");
  out<<"{\"value\":"<<value<<",\"valid_process\":"<<(valid?"true":"false")<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"q0\":"<<q0<<",\"q3\":"<<q3<<",\"kf_target\":"<<kft->FindClosestKF(target,2212)<<",\"kf_reference\":"<<kft->FindClosestKF(1000060120,2212)<<",\"reference_q_value\":"<<utils::mec::Qvalue(1000060120,probe)<<",\"optional_qshift\":"<<(shifter?shifter->Shift(state->InitState().Tgt()):0.)<<"}\n";
  if(++count%100==0){out.flush();std::cout<<"SuSAv2 QE native progress "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete I/O");std::cout<<"SuSAv2 QE native complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
