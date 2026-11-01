// Development-only fresh-process SuSAv2 QE observer. All values call GENIE.
#include <cmath>
#include <Math/Functor.h>
#include <Math/Integrator.h>
#include <algorithm>
#include <vector>
#include <complex>
#include "Framework/Conventions/Controls.h"
#include "Physics/HadronTensors/SuSAv2QELHadronTensorModel.h"
#define protected public
#include "Physics/HadronTensors/TabulatedLabFrameHadronTensor.h"
#undef protected
#include <Math/AdaptiveIntegratorMultiDim.h>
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
#include "Physics/Multinucleon/XSection/EmpiricalMECPXSec2015.h"
#include "empirical_susa_child.h"
class EmpiricalProjectionChild final:public XSecAlgorithmI {
 const XSecAlgorithmI*model;const Algorithm*alg;const SuSAv2QELHadronTensorModel*tensors;const FermiMomentumTable*kft;const QvalueShifter*shifter;
public:
 double tolerance=1e-9;int cap=5000000;mutable std::vector<std::pair<int,EmpiricalTensorProjection>> records;
 EmpiricalProjectionChild(const XSecAlgorithmI*m,const Algorithm*a,const SuSAv2QELHadronTensorModel*t,const FermiMomentumTable*k,const QvalueShifter*s):XSecAlgorithmI("diffxsec::DeterministicSuSATotalDomain"),model(m),alg(a),tensors(t),kft(k),shifter(s){}
 double XSec(const Interaction*,KinePhaseSpace_t)const override{throw std::runtime_error("Only child Integral is defined");}
 double Integral(const Interaction*in)const override{auto r=project_susa(model,alg,tensors,kft,shifter,in,tolerance,cap);if(r.status!=0)throw std::runtime_error("Child adaptive projection failed requested budget");records.emplace_back(in->InitState().Tgt().HitNucPdg(),r);return r.value;}
 bool ValidProcess(const Interaction*in)const override{return model->ValidProcess(in);}
};
class EmpiricalProjectionParent final:public EmpiricalMECPXSec2015 {
public:
 EmpiricalProjectionParent(){fOwnsSubstruc=true;fOwnedSubAlgMp=new AlgMap;}
 void Add(const std::string&key,Algorithm*value){(*fOwnedSubAlgMp)[key]=value;}
};
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("mec_empirical_tensor SuSAv2 INPUT NEW_OUTPUT [consumer:key=value]");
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
  else if(consumer=="integrator"){
   if(key!="NSV-Q3Max")throw std::runtime_error("Only live total-domain NSV-Q3Max accepted");
   auto*owner=pool->FindRegistry("genie::SuSAv2QELPXSec",config);if(!owner)throw std::runtime_error("Missing owner registry");
   if(!owner->Exists("XSec-Integrator"))owner=pool->FindRegistry("genie::SuSAv2QELPXSec","Default");
   if(!owner||!owner->Exists("XSec-Integrator"))throw std::runtime_error("Unresolved integrator binding");
   auto id=owner->GetAlg("XSec-Integrator");if(id.name!="genie::MECXSec"||id.config!="Default")throw std::runtime_error("Only actual MECXSec/Default binding supported");
   r=pool->FindRegistry(id.name,id.config);if(!r)throw std::runtime_error("Missing selected integrator registry");
   const double v=std::stod(value);if(!std::isfinite(v)||v<=0)throw std::runtime_error("Invalid NSV-Q3Max");
   r->UnLock();r->InhibitItemLocks();r->Set(key,v);r->RestoreItemLocks();r->Lock();continue;
  }
  else if(consumer=="empirical")r=pool->FindRegistry("genie::EmpiricalMECPXSec2015","Default");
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
 const auto*actual_integrator=alg->SubAlg("XSec-Integrator");if(!actual_integrator||actual_integrator->Id().Name()!="genie::MECXSec"||actual_integrator->Id().Config()!="Default")throw std::runtime_error("Total-domain profile requires actual MECXSec/Default child");
 const std::string table_name=alg->GetConfig().GetString("FermiMomentumTable");
 auto*table_pool=FermiMomentumTablePool::Instance();if(!table_pool->fKFSets.count(table_name))throw std::runtime_error("Unknown requested kF table; native fallback excluded");
 const auto*kft=table_pool->GetTable(table_name);if(!kft)throw std::runtime_error("Missing kF table");
 for(auto [ion,value]:kf_overrides){if(!std::isfinite(value)||value<=0)throw std::runtime_error("Invalid kF override");auto*mutable_table=const_cast<FermiMomentumTable*>(kft);auto entry=mutable_table->fKFSets.find(ion);if(entry==mutable_table->fKFSets.end())throw std::runtime_error("Override requires an existing table entry");entry->second.p=value;}
 auto*shifter=alg->GetConfig().Exists("QvalueShifterAlg")?dynamic_cast<const QvalueShifter*>(alg->SubAlg("QvalueShifterAlg")):nullptr;
 auto*ordinary_parent=AlgFactory::Instance()->GetAlgorithm("genie::EmpiricalMECPXSec2015","Default");
 if(ordinary_parent->GetConfig().Exists("IntegrateForReweighting")&&ordinary_parent->GetConfig().GetBool("IntegrateForReweighting"))throw std::runtime_error("Only normal empirical parent supported");
 for(auto current:{"CC","EM"}){auto*child=ordinary_parent->SubAlg(std::string("XSecModel-QEL-")+current);if(child->Id().Name()!="genie::HybridXSecAlgorithm"||child->Id().Config()!="SuSAv2-QEL"||child->SubAlg("DefaultXSecAlg")!=alg)throw std::runtime_error("Expected actual shared nuclear Hybrid/SuSAv2-QEL default binding");}
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::EmpiricalMECPXSec2015\",\"config\":\"Default\",\"qe_config\":"<<quote(config)<<",\"registry_consumer\":\"genie::SuSAv2QELPXSec\",\"registry\":";registry(out,alg->GetConfig());
 out<<",\"optional_kinematics_added\":"<<(optional_kinematics_added?"true":"false")<<",\"kinematics_registry\":";if(auto*r=pool->FindRegistry("CommonParamList/Kinematics"))registry(out,*r);else out<<"null";
 out<<",\"empirical_registry\":";registry(out,ordinary_parent->GetConfig());
 out<<",\"explicit_deterministic_child_profile\":true,\"literal_native_stochastic_Integral\":false,\"selected_qe_registries\":{";
 bool first_qe=true;for(auto current:{"CC","EM"}){if(!first_qe)out<<',';first_qe=false;out<<quote(current)<<':';registry(out,ordinary_parent->SubAlg(std::string("XSecModel-QEL-")+current)->GetConfig());}out<<'}';
 out<<",\"tensor_registry\":";registry(out,alg->SubAlg("HadronTensorAlg")->GetConfig());
 out<<",\"integrator_algorithm\":"<<quote(actual_integrator->Id().Name())<<",\"integrator_configuration\":"<<quote(actual_integrator->Id().Config());
 out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"ckm_registry\":";registry(out,*pool->CommonList("Param","CKM"));
 if(shifter){out<<",\"shifter_registry\":";registry(out,shifter->GetConfig());}
 out<<",\"alpha\":"<<constants::kAem<<",\"gf\":"<<constants::kGF<<",\"em_q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<",\"kf_table\":"<<quote(table_name)<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","SuSAv2QELPXSec.xml","SuSAv2QELHadronTensorModel.xml","FermiMomentumTables.xml","MECXSec.xml","QvalueShifter.xml","EmpiricalMECPXSec2015.xml","HybridXSecAlgorithm.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"quadrature_profile\":\"native_MECXSec_rectangle_QE_threshold_independent_cell_GSL\"}\n";
 if(alg->GetConfig().GetInt("Model-Config")!=1)throw std::runtime_error("Split observer only native named SuSAv2 mode1");
 const auto*tensor_model=dynamic_cast<const SuSAv2QELHadronTensorModel*>(alg->SubAlg("HadronTensorAlg"));if(!tensor_model)throw std::runtime_error("Missing native tensor provider");
 EmpiricalProjectionParent parent;std::map<std::string,EmpiricalProjectionChild*> children;
 for(auto current:{"CC","NC","EM"}){auto*p=new EmpiricalProjectionChild(model,alg,tensor_model,kft,shifter);children[current]=p;parent.Add(std::string("XSecModel-QEL-")+current,p);}parent.Configure(ordinary_parent->GetConfig());
 int target,probe,cluster,cap;double energy,tolerance;std::string current;size_t count=0;
 while(in>>target>>probe>>current>>cluster>>energy>>tolerance>>cap){
  if(!std::isfinite(energy)||energy<=0||!std::isfinite(tolerance)||tolerance<=0||cap<1000||cap>5000000||(current!="CC"&&current!="EM")||(cluster!=2000000200&&cluster!=2000000201&&cluster!=2000000202))throw std::runtime_error("Invalid empirical projection row");
  if((current=="EM"&&probe!=11)||(current=="CC"&&std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16))throw std::runtime_error("Unsupported probe/current");
  InitialState initial(target,probe);if(!initial.Tgt().IsNucleus()||initial.Tgt().A()<2)throw std::runtime_error("Complex nuclear target required");
  double mi=initial.Probe()->Mass();if(energy<=mi)throw std::runtime_error("Below incoming mass");initial.SetProbeP4(TLorentzVector(0,0,std::sqrt(energy*energy-mi*mi),energy));initial.TgtPtr()->SetHitNucPdg(cluster);
  Interaction state(initial,ProcessInfo(kScMEC,current=="CC"?kIntWeakCC:kIntEM));
  auto*child=children.at(current);child->records.clear();child->tolerance=tolerance;child->cap=cap;double value=parent.Integral(&state);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native empirical parent");
  if(child->records.size()!=(current=="CC"?1u:2u))throw std::runtime_error("Unexpected native selected-child call count");
  out<<"{\"value\":"<<value<<",\"target\":"<<target<<",\"probe\":"<<probe<<",\"current\":"<<quote(current)<<",\"cluster\":"<<cluster<<",\"energy\":"<<energy<<",\"children\":[";
  bool first=true;for(const auto&r:child->records){if(!first)out<<',';first=false;out<<"{\"hit\":"<<r.first<<",\"projection\":"<<r.second.metadata<<'}';}out<<"]}\n";out.flush();std::cout<<"Native empirical deterministic composition checkpoint "<<++count<<" value "<<value<<'\n'<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
