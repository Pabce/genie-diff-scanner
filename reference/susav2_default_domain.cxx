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
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("qel_susav2_total_domain CONFIG INPUT NEW_OUTPUT [consumer:key=value]");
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
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::SuSAv2QELPXSec\",\"config\":"<<quote(config)<<",\"registry\":";registry(out,alg->GetConfig());
 out<<",\"optional_kinematics_added\":"<<(optional_kinematics_added?"true":"false")<<",\"kinematics_registry\":";if(auto*r=pool->FindRegistry("CommonParamList/Kinematics"))registry(out,*r);else out<<"null";
 out<<",\"tensor_registry\":";registry(out,alg->SubAlg("HadronTensorAlg")->GetConfig());
 out<<",\"integrator_algorithm\":"<<quote(actual_integrator->Id().Name())<<",\"integrator_configuration\":"<<quote(actual_integrator->Id().Config());
 out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"ckm_registry\":";registry(out,*pool->CommonList("Param","CKM"));
 if(shifter){out<<",\"shifter_registry\":";registry(out,shifter->GetConfig());}
 out<<",\"alpha\":"<<constants::kAem<<",\"gf\":"<<constants::kGF<<",\"em_q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<",\"kf_table\":"<<quote(table_name)<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","SuSAv2QELPXSec.xml","SuSAv2QELHadronTensorModel.xml","FermiMomentumTables.xml","MECXSec.xml","QvalueShifter.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"quadrature_profile\":\"native_MECXSec_rectangle_QE_threshold_independent_cell_GSL\"}\n";
 if(alg->GetConfig().GetInt("Model-Config")!=1)throw std::runtime_error("Split observer only native named SuSAv2 mode1");
 const auto*tensor_model=dynamic_cast<const SuSAv2QELHadronTensorModel*>(alg->SubAlg("HadronTensorAlg"));if(!tensor_model)throw std::runtime_error("Missing native tensor provider");
 auto removal_ion=[](int a){return a<=4?1000020040:a<9?1000030060:a<15?1000060120:a<22?1000080160:a<40?1000120240:a<56?1000180400:a<119?1000260560:a<206?1000501190:1000822080;};
 auto unique_edges=[](std::vector<double>v){std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());return v;};
 const double qmax=alg->SubAlg("XSec-Integrator")->GetConfig().GetDouble("NSV-Q3Max");if(!std::isfinite(qmax)||qmax<=0)throw std::runtime_error("Invalid live total-domain limit");
 int target,probe,hit,cap;double energy,tolerance;size_t count=0;
 while(in>>target>>probe>>hit>>energy>>tolerance>>cap){
  for(double x:{energy,tolerance})if(!std::isfinite(x))throw std::runtime_error("Nonfinite bin input");
  if(energy<=0||tolerance<=0||cap<1000||cap>5000000)throw std::runtime_error("Invalid bin profile");
  const int ap=std::abs(probe);const bool em=probe==11;if(!em&&ap!=12&&ap!=14&&ap!=16)throw std::runtime_error("Unsupported probe");
  std::unique_ptr<Interaction>state(em?Interaction::QELEM(target,hit,probe,energy):Interaction::QELCC(target,hit,probe,energy));
  const double mi=state->InitState().Probe()->Mass(),mf=state->FSPrimLepton()->Mass();
  if(energy<=mi)throw std::runtime_error("Incident energy below mass");
  const double ki=std::sqrt(energy*energy-mi*mi);state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,ki,energy));
  if(!model->ValidProcess(state.get()))throw std::runtime_error("Invalid native QE process");
  const auto kind=em?(hit==2212?kHT_QE_EM_proton:kHT_QE_EM_neutron):kHT_QE_Full;
  const auto*tensor=dynamic_cast<const TabulatedLabFrameHadronTensor*>(tensor_model->GetTensor(1000060120,kind));if(!tensor)throw std::runtime_error("Missing native selected tensor");
  const double reference_q=utils::mec::Qvalue(1000060120,probe);
  double shift=alg->GetConfig().GetDouble("RFG-NucRemovalE@Pdg="+std::to_string(removal_ion((target/10)%1000)))-alg->GetConfig().GetDouble("RFG-NucRemovalE@Pdg=1000060120");
  if(shifter)shift+=(reference_q+shift)*shifter->Shift(state->InitState().Tgt());
  const double cut=em?KPhaseSpace::GetQ2MinEM():controls::kMinQ2Limit;
  const bool above=state->PhaseSpace().IsAboveThreshold();const double threshold=state->PhaseSpace().Threshold(),hitmass=state->InitState().Tgt().HitNucP4Ptr()->M(),recoilmass=state->RecoilNucleon()->Mass();
  const double elower=energy<qmax?mf:std::sqrt(mf*mf+(energy-qmax)*(energy-qmax));const double cosine_min=energy<qmax?-1.:std::sqrt(1-(qmax/energy)*(qmax/energy));
  const double lower=std::max(0.,shift+tensor->q0Min()),upper=above?std::min(energy-elower,shift+tensor->q0Max()):lower;
  const double scale=em?1.:1e10;size_t calls=0,outer_calls=0,inner_panels=0;int status=0;double max_inner_error=0,outer_error=0,value=0;
  auto native_density=[&](double q0,double q3){
   if(++calls>static_cast<size_t>(cap))throw std::runtime_error("Explicit native density evaluation cap exhausted");
   if(calls%100000==0)std::cout<<"SuSAv2 total-domain row "<<count<<" calls "<<calls<<'\n'<<std::flush;
   double tl,cosine,jac;if(utils::mec::GetTmuCostFromq0q3(q0,q3,energy,mf,tl,cosine,jac)!=0)return 0.;
   state->KinePtr()->SetKV(kKVTl,tl);state->KinePtr()->SetKV(kKVctl,cosine);state->KinePtr()->SetKV(kKVQ0,q0);state->KinePtr()->SetKV(kKVQ3,q3);
   double result=model->XSec(state.get(),kPSTlctl)*jac*scale;if(!std::isfinite(result))throw std::runtime_error("Nonfinite native density");return result;
  };
  auto at_q0=[&](double q0){
   ++outer_calls;const double kf=std::sqrt(std::max(0.,(energy-q0)*(energy-q0)-mf*mf));
   const double lo=std::max({tensor->qMagMin(),std::abs(energy-kf),std::sqrt(q0*q0+cut)}),hi=std::min(tensor->qMagMax(),std::sqrt(std::max(0.,energy*energy+kf*kf-2*energy*kf*cosine_min)));
   if(hi<=lo)return 0.;
   std::vector<double>edges={lo,hi};
   for(double qt:tensor->fqmagPoints){double rad=energy/ki*qt*qt+energy*energy+kf*kf-energy/ki*(ki*ki+kf*kf);if(rad>0){double q=std::sqrt(rad);if(q>lo&&q<hi)edges.push_back(q);}}
   edges=unique_edges(edges);double total=0,error=0;
   ROOT::Math::Functor1D function([&](double q3){return native_density(q0,q3);});
   for(size_t j=1;j<edges.size();++j){ROOT::Math::Integrator ig(function,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,tolerance*.1,10000);total+=ig.Integral(edges[j-1],edges[j]);error+=ig.Error();status=std::max(status,ig.Status());++inner_panels;}
   if(!std::isfinite(total)||!std::isfinite(error))throw std::runtime_error("Nonfinite inner quadrature");max_inner_error=std::max(max_inner_error,error);return total;
  };
  std::vector<double>outer_edges={lower,upper};
  if(upper>lower){
   auto append=[&](double q0){if(q0>lower&&q0<upper)outer_edges.push_back(q0);};
   for(double q0:tensor->fq0Points)append(q0+shift);
   // Independent adaptive outer rule: only cell and rectangle/Q² intersections
   // are explicit cuts; remaining continuous changes are resolved by GSL.
   for(double q3:{tensor->qMagMin(),tensor->qMagMax()}){
    if(q3*q3>cut)append(std::sqrt(q3*q3-cut));
    for(double sign:{-1.,1.}){double kf=energy+sign*q3;if(kf>=0)append(energy-std::sqrt(kf*kf+mf*mf));}
   }
   for(double q:tensor->fqmagPoints)for(double momentum:{energy,ki})for(double c:{1.,cosine_min}){double disc=q*q-momentum*momentum*(1-c*c);if(disc>=0)for(double sign:{-1.,1.}){double k=momentum*c+sign*std::sqrt(disc);if(k>=0)append(energy-std::sqrt(k*k+mf*mf));}}
   outer_edges=unique_edges(outer_edges);ROOT::Math::Functor1D function(at_q0);
   for(size_t j=1;j<outer_edges.size();++j){ROOT::Math::Integrator ig(function,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,tolerance,10000);value+=ig.Integral(outer_edges[j-1],outer_edges[j]);outer_error+=ig.Error();status=std::max(status,ig.Status());}
  }
  const double error=outer_error+std::max(0.,upper-lower)*max_inner_error;
  if(!std::isfinite(value)||!std::isfinite(error))throw std::runtime_error("Nonfinite total quadrature");
  // Estimated errors are not rigorous bounds; a failed requested budget cannot
  // be accepted merely because ROOT returns status0, including zero values.
  if(error>std::max(1e-18,tolerance*std::abs(value)))status=std::max(status,4);
  out<<"{\"target_z\":"<<state->InitState().Tgt().Z()<<",\"target_n\":"<<state->InitState().Tgt().N()<<",\"selected_hit_count\":"<<(hit==2212?state->InitState().Tgt().Z():state->InitState().Tgt().N())<<",\"applied_q2_cut\":"<<cut<<",\"incoming_momentum\":"<<ki<<",\"guard_energy\":"<<energy<<",\"q0_lower\":"<<lower<<",\"q0_upper\":"<<upper<<",\"value\":"<<value/scale<<",\"error_estimate\":"<<error/scale<<",\"outer_error_estimate\":"<<outer_error/scale<<",\"max_inner_error_estimate\":"<<max_inner_error/scale<<",\"status\":"<<status<<",\"evaluations\":"<<calls<<",\"calls\":"<<calls<<",\"outer_calls\":"<<outer_calls<<",\"inner_panels\":"<<inner_panels<<",\"cap\":"<<cap<<",\"relative_tolerance\":"<<tolerance<<",\"scaled_absolute_tolerance\":1e-18,\"integrand_scale\":"<<scale<<",\"native_threshold\":"<<threshold<<",\"above_threshold\":"<<(above?"true":"false")<<",\"hit_mass\":"<<hitmass<<",\"recoil_mass\":"<<recoilmass<<",\"q3max\":"<<qmax<<",\"lepton_energy_lower\":"<<elower<<",\"cosine_lower\":"<<cosine_min<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"kf_target\":"<<kft->FindClosestKF(target,2212)<<",\"kf_reference\":"<<kft->FindClosestKF(1000060120,2212)<<",\"reference_q_value\":"<<reference_q<<",\"optional_qshift\":"<<(shifter?shifter->Shift(state->InitState().Tgt()):0.)<<"}\n";
  out.flush();std::cout<<"SuSAv2 total-domain checkpoint "<<++count<<" value "<<value/scale<<" status "<<status<<" calls "<<calls<<'\n'<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
