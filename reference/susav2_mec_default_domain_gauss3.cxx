// Development-only fresh-process SuSAv2 inclusive MEC EM observer. All values call GENIE.
#include <cmath>
#include <Math/Functor.h>
#include <Math/Integrator.h>
#include <algorithm>
#include <vector>
#include <complex>
#include "Framework/Conventions/Controls.h"
#include "Physics/HadronTensors/SuSAv2MECHadronTensorModel.h"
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
#include "Framework/EventGen/InteractionListGeneratorI.h"
#include "Framework/EventGen/InteractionList.h"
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
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("susav2_mec_default_domain CONFIG INPUT NEW_OUTPUT [consumer:key=value]");
 const std::string config=argv[1];
 if(config!="Default")throw std::runtime_error("Baseline MEC observer requires Default");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("MEC");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();std::map<int,double>kf_overrides;bool optional_kinematics_added=false;
 for(int i=4;i<argc;++i){std::string token=argv[i];auto eq=token.rfind('=');auto colon=token.find(':');
  if(eq==std::string::npos||colon==std::string::npos||colon>eq)throw std::runtime_error("Malformed scoped override");
  std::string consumer=token.substr(0,colon),key=token.substr(colon+1,eq-colon-1),value=token.substr(eq+1);
  if(consumer=="cut"){if(key!="EM-Q2-min")throw std::runtime_error("Unknown cut");const double x=std::stod(value);if(!std::isfinite(x)||x<=0)throw std::runtime_error("Invalid EM-Q2-min");auto*r=pool->CommonList("Param","Kinematics");if(!r){r=new Registry("Kinematics",false);pool->fRegistryPool.emplace("CommonParamList/Kinematics",r);pool->fConfigKeyList.push_back("CommonParamList/Kinematics");optional_kinematics_added=true;}r->UnLock();r->InhibitItemLocks();r->Set(key,x);r->RestoreItemLocks();r->Lock();continue;}
  if(consumer=="kf"){kf_overrides[std::stoi(key)]=std::stod(value);continue;}
  Registry*r=nullptr;
  if(consumer=="model")r=pool->FindRegistry("genie::SuSAv2MECPXSec",config);
  else if(consumer=="integrator"){
   if(key!="NSV-Q3Max")throw std::runtime_error("Only live total-domain NSV-Q3Max accepted");
   auto*owner=pool->FindRegistry("genie::SuSAv2MECPXSec",config);if(!owner)throw std::runtime_error("Missing owner registry");
   if(!owner->Exists("NumericalIntegrationAlg"))owner=pool->FindRegistry("genie::SuSAv2MECPXSec","Default");
   if(!owner||!owner->Exists("NumericalIntegrationAlg"))throw std::runtime_error("Unresolved integrator binding");
   auto id=owner->GetAlg("NumericalIntegrationAlg");if(id.name!="genie::MECXSec"||id.config!="Default")throw std::runtime_error("Only actual MECXSec/Default binding supported");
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
  else if(key.rfind("RFG-NucRemovalE@Pdg=",0)==0||key.rfind("QvalueShift",0)==0||key.rfind("MEC-",0)==0||key=="CKM-Vud"||r->Exists(key))r->Set(key,std::stod(value));
  else throw std::runtime_error("Unknown continuous key");
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::SuSAv2MECPXSec",config);auto*model=dynamic_cast<const XSecAlgorithmI*>(alg);if(!model)throw std::runtime_error("Missing MEC algorithm");
 const auto*actual_integrator=alg->SubAlg("NumericalIntegrationAlg");if(!actual_integrator||actual_integrator->Id().Name()!="genie::MECXSec"||actual_integrator->Id().Config()!="Default")throw std::runtime_error("Total-domain profile requires actual MECXSec/Default child");
 const std::string table_name=alg->GetConfig().GetString("FermiMomentumTable");
 auto*table_pool=FermiMomentumTablePool::Instance();if(!table_pool->fKFSets.count(table_name))throw std::runtime_error("Unknown requested kF table; native fallback excluded");
 const auto*kft=table_pool->GetTable(table_name);if(!kft)throw std::runtime_error("Missing kF table");
 for(auto [ion,value]:kf_overrides){if(!std::isfinite(value)||value<=0)throw std::runtime_error("Invalid kF override");auto*mutable_table=const_cast<FermiMomentumTable*>(kft);auto entry=mutable_table->fKFSets.find(ion);if(entry==mutable_table->fKFSets.end())throw std::runtime_error("Override requires an existing table entry");entry->second.p=value;}
 const auto*list_algorithm=AlgFactory::Instance()->GetAlgorithm("genie::MECInteractionListGenerator","EM-Default");
 const auto*list_generator=dynamic_cast<const InteractionListGeneratorI*>(list_algorithm);
 if(!list_generator)throw std::runtime_error("Missing selected interaction-list generator");
 auto*shifter=alg->GetConfig().Exists("QvalueShifterAlg")?dynamic_cast<const QvalueShifter*>(alg->SubAlg("QvalueShifterAlg")):nullptr;
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::SuSAv2MECPXSec\",\"config\":"<<quote(config)<<",\"registry\":";registry(out,alg->GetConfig());
 out<<",\"optional_kinematics_added\":"<<(optional_kinematics_added?"true":"false")<<",\"kinematics_registry\":";if(auto*r=pool->FindRegistry("CommonParamList/Kinematics"))registry(out,*r);else out<<"null";
 out<<",\"interaction_list_registry\":";registry(out,list_algorithm->GetConfig());
 out<<",\"tensor_registry\":";registry(out,alg->SubAlg("HadronTensorAlg")->GetConfig());
 out<<",\"integrator_algorithm\":"<<quote(actual_integrator->Id().Name())<<",\"integrator_configuration\":"<<quote(actual_integrator->Id().Config());
 out<<",\"integrator_registry\":";registry(out,alg->SubAlg("NumericalIntegrationAlg")->GetConfig());
 out<<",\"ckm_registry\":";registry(out,*pool->CommonList("Param","CKM"));
 if(shifter){out<<",\"shifter_registry\":";registry(out,shifter->GetConfig());}
 out<<",\"alpha\":"<<constants::kAem<<",\"gf\":"<<constants::kGF<<",\"em_q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<",\"kf_table\":"<<quote(table_name)<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","SuSAv2MECPXSec.xml","SuSAv2MECHadronTensorModel.xml","FermiMomentumTables.xml","MECXSec.xml","MECInteractionListGenerator.xml","EventGenerator.xml","QvalueShifter.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"quadrature_profile\":\"native_MECXSec_rectangle_hit_unset_MEC_threshold_independent_native_cells_Gauss_observed_nodes\"}\n";
 if(shifter||alg->GetConfig().Exists("MECScaleAlg"))throw std::runtime_error("Baseline excludes optional shifter/scaler");
 const auto*tensor_model=dynamic_cast<const SuSAv2MECHadronTensorModel*>(alg->SubAlg("HadronTensorAlg"));if(!tensor_model)throw std::runtime_error("Missing native tensor provider");
 auto unique_edges=[](std::vector<double>v){std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());return v;};
 const double qmax=alg->SubAlg("NumericalIntegrationAlg")->GetConfig().GetDouble("NSV-Q3Max");if(!std::isfinite(qmax)||qmax<=0)throw std::runtime_error("Invalid live total-domain limit");
 int target,probe,hit,order,first_panel,panel_count,cap;double energy;size_t count=0;
 while(in>>target>>probe>>hit>>energy>>order>>first_panel>>panel_count>>cap){
  const bool preflight=order<0;order=std::abs(order);
  if(!std::isfinite(energy)||energy<=0||(order!=2&&order!=3&&order!=4)||first_panel<0||panel_count<0||cap<1||cap>12000000)throw std::runtime_error("Invalid fixed-rule request");
  if(probe!=11||target!=1000180400||hit!=0)throw std::runtime_error("This observer is bounded to Ar40 e- inclusive hit-unset MEC");
  std::unique_ptr<Interaction>state(Interaction::MECEM(target,probe,energy));
  std::unique_ptr<InteractionList> selected(list_generator->CreateInteractionList(state->InitState()));
  if(!selected||selected->size()!=1||selected->at(0)->InitState().Tgt().HitNucIsSet()||!selected->at(0)->ProcInfo().IsEM()||!selected->at(0)->ProcInfo().IsMEC())throw std::runtime_error("Expected exactly one hit-unset inclusive EM MEC interaction");
  if(state->InitState().Tgt().HitNucIsSet())throw std::runtime_error("Hit cluster must be unset");
  const double mi=state->InitState().Probe()->Mass(),mf=state->FSPrimLepton()->Mass();
  if(energy<=mi)throw std::runtime_error("Incident energy below mass");
  const double ki=std::sqrt(energy*energy-mi*mi);state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,ki,energy));
  if(!model->ValidProcess(state.get()))throw std::runtime_error("Invalid native MEC process");
  const auto kind=kHT_MEC_EM;
  const auto*tensor=dynamic_cast<const TabulatedLabFrameHadronTensor*>(tensor_model->GetTensor(1000060120,kind));if(!tensor)throw std::runtime_error("Missing native selected tensor");
  const double reference_q=utils::mec::Qvalue(1000060120,probe);
  const double shift=2*alg->GetConfig().GetDouble("RFG-NucRemovalE@Pdg=1000180400")-4*alg->GetConfig().GetDouble("RFG-NucRemovalE@Pdg=1000060120");
  if(shifter)throw std::runtime_error("Full/default observer excludes optional QvalueShifter");
  const double cut=KPhaseSpace::GetQ2MinEM();
  const bool above=state->PhaseSpace().IsAboveThreshold();const double threshold=state->PhaseSpace().Threshold(),hitmass=0,recoilmass=0;
  const double elower=energy<qmax?mf:std::sqrt(mf*mf+(energy-qmax)*(energy-qmax));const double cosine_min=energy<qmax?-1.:std::sqrt(1-(qmax/energy)*(qmax/energy));
  const double lower=std::max(0.,shift+tensor->q0Min()),upper=above?std::min(energy-elower,shift+tensor->q0Max()):lower;
  std::vector<double>nodes,weights;
  if(order==2){nodes={.21132486540518711775,.78867513459481288225};weights={.5,.5};}
  else if(order==3){nodes={.11270166537925831148,.5,.88729833462074168852};weights={.27777777777777777778,.44444444444444444444,.27777777777777777778};}
  else{nodes={.06943184420297371239,.33000947820757186760,.66999052179242813240,.93056815579702628761};weights={.17392742256872692869,.32607257743127307131,.32607257743127307131,.17392742256872692869};}
  std::vector<double>outer_edges={lower};
  if(upper>lower){
   outer_edges.push_back(upper);
   auto append=[&](double q0){if(std::isfinite(q0)&&q0>lower&&q0<upper)outer_edges.push_back(q0);};
   for(double q0:tensor->fq0Points)append(q0+shift);
   // Intersections of native tensor knot surfaces with the outgoing rectangle,
   // physical-momentum contraction, guard support and the applied guard Q2 cut.
   // These are partitions, not transfer vetoes. Every density calls native XSec.
   for(double q:tensor->fqmagPoints){
    if(q*q>=cut)append(std::sqrt(q*q-cut));
    for(double momentum:{energy,ki})for(double c:{1.,cosine_min}){
     const double disc=q*q-momentum*momentum*(1-c*c);
     if(disc>=0)for(double sign:{-1.,1.}){
      const double k=momentum*c+sign*std::sqrt(disc);
      if(k>=0)append(energy-std::sqrt(k*k+mf*mf));
     }
    }
    const double disc=q*q+(1-ki/energy)*mf*mf-ki/energy*cut;
    if(disc>=0)for(double sign:{-1.,1.})append(energy-ki+sign*std::sqrt(disc));
   }
   const double delta=(cut+mf*mf)/(2*energy);
   append(energy-(mf*mf+delta*delta)/(2*delta));
   const double aa=energy*energy*(1-cosine_min*cosine_min),dd=cut+mf*mf;
   const double disc=energy*energy*cosine_min*cosine_min*(dd*dd-4*aa*mf*mf);
   if(aa>0&&disc>=0)for(double sign:{-1.,1.})append(energy-(energy*dd+sign*std::sqrt(disc))/(2*aa));
  }
  outer_edges=unique_edges(outer_edges);
  // Inner native physical-tensor cell knots mapped into guard q3; the Jacobian
  // of guard(q0,q3) -> (Tl,cos) is q3/(energy*kout), not q3/(ki*kout).
  auto inner_edges=[&](double q0){
   const double k=std::sqrt(std::max(0.,(energy-q0)*(energy-q0)-mf*mf));
   const double lo=std::max({tensor->qMagMin(),std::abs(energy-k),std::sqrt(q0*q0+cut)});
   const double hi=std::min(tensor->qMagMax(),std::sqrt(std::max(0.,energy*energy+k*k-2*energy*k*cosine_min)));
   if(hi<=lo)return std::vector<double>{};
   std::vector<double>edges={lo,hi};
   for(double q:tensor->fqmagPoints){
    const double rad=energy/ki*q*q+energy*energy+k*k-energy/ki*(ki*ki+k*k);
    if(rad>0){const double g=std::sqrt(rad);if(g>lo&&g<hi)edges.push_back(g);}
   }
   return unique_edges(edges);
  };
  std::vector<size_t>panel_nodes;
  size_t planned=0;
  for(size_t i=1;i<outer_edges.size();++i){
   size_t n=0;const double width=outer_edges[i]-outer_edges[i-1];
   for(double node:nodes){const auto edges=inner_edges(outer_edges[i-1]+width*node);if(!edges.empty())n+=(edges.size()-1)*nodes.size();}
   panel_nodes.push_back(n);planned+=n;
  }
  if(planned>12000000)throw std::runtime_error("Full-profile planned nodes exceed fixed twelve-million bound");
  const size_t begin=preflight?0:static_cast<size_t>(first_panel),end=preflight?panel_nodes.size():begin+static_cast<size_t>(panel_count);
  if(begin>end||end>panel_nodes.size())throw std::runtime_error("Invalid native outer-panel chunk range");
  size_t selected_nodes=0;for(size_t i=begin;i<end;++i)selected_nodes+=panel_nodes[i];
  if(!preflight&&selected_nodes>static_cast<size_t>(cap))throw std::runtime_error("Planned native chunk exceeds request cap");
  const std::string node_file=std::string(argv[3])+".row-"+std::to_string(count)+".nodes.bin";
  if(!preflight&&std::ifstream(node_file).good())throw std::runtime_error("Refuse existing observed-node file");
  std::ofstream observed;if(!preflight){observed.open(node_file,std::ios::binary);if(!observed)throw std::runtime_error("Cannot open observed-node file");}
  size_t calls=0;double value=0,measure=0;int status=0;
  if(!preflight)for(size_t i=begin;i<end;++i){
   const double width=outer_edges[i+1]-outer_edges[i];
   for(size_t a=0;a<nodes.size();++a){
    const double q0=outer_edges[i]+width*nodes[a];const auto edges=inner_edges(q0);
    for(size_t j=1;j<edges.size();++j)for(size_t b=0;b<nodes.size();++b){
     const double q3=edges[j-1]+(edges[j]-edges[j-1])*nodes[b];
     const double weight=width*weights[a]*(edges[j]-edges[j-1])*weights[b];
     double tl,cosine,jac;if(utils::mec::GetTmuCostFromq0q3(q0,q3,energy,mf,tl,cosine,jac)!=0)throw std::runtime_error("Native planned-node inversion failed");
     state->KinePtr()->SetKV(kKVTl,tl);state->KinePtr()->SetKV(kKVctl,cosine);state->KinePtr()->SetKV(kKVQ0,q0);state->KinePtr()->SetKV(kKVQ3,q3);
     const double density=model->XSec(state.get(),kPSTlctl)*jac;
     if(!std::isfinite(density)||!std::isfinite(weight)||weight<=0)throw std::runtime_error("Nonfinite density or malformed native weight");
     if(++calls>static_cast<size_t>(cap))throw std::runtime_error("Native chunk density cap exhausted");
     const double row[4]={q0,q3,weight,density};observed.write(reinterpret_cast<const char*>(row),sizeof(row));
     value+=weight*density;measure+=weight;
    }
   }
   observed.flush();std::cout<<"Full-domain fixed rule order "<<order<<" panel "<<i+1<<'/'<<end<<" observed nodes "<<calls<<'\n'<<std::flush;
  }
  if(!preflight&&(calls!=selected_nodes||!observed))throw std::runtime_error("Incomplete native observed-node chunk");
  if(!std::isfinite(value)||!std::isfinite(measure))throw std::runtime_error("Nonfinite accumulated native integral or measure");
  out<<"{\"preflight\":"<<(preflight?"true":"false")<<",\"order\":"<<order<<",\"first_panel\":"<<begin<<",\"panel_count\":"<<end-begin<<",\"total_panels\":"<<panel_nodes.size()<<",\"planned_total_nodes\":"<<planned<<",\"selected_nodes\":"<<selected_nodes<<",\"calls\":"<<calls<<",\"cap\":"<<cap<<",\"value\":"<<value<<",\"guard_measure\":"<<measure<<",\"status\":"<<status<<",\"error_estimate\":null,\"node_file\":"<<(preflight?"null":quote(node_file))<<",\"node_record\":\"native_endian_float64:q0,q3,guard_dq0_dq3_weight,native_d2TlCos_times_guard_jacobian\",\"target_z\":"<<state->InitState().Tgt().Z()<<",\"target_n\":"<<state->InitState().Tgt().N()<<",\"inclusive_interaction_count\":"<<1<<",\"applied_q2_cut\":"<<cut<<",\"incoming_momentum\":"<<ki<<",\"guard_energy\":"<<energy<<",\"q0_lower\":"<<lower<<",\"q0_upper\":"<<upper<<",\"native_threshold\":"<<threshold<<",\"above_threshold\":"<<(above?"true":"false")<<",\"hit_mass\":"<<hitmass<<",\"recoil_mass\":"<<recoilmass<<",\"q3max\":"<<qmax<<",\"lepton_energy_lower\":"<<elower<<",\"cosine_lower\":"<<cosine_min<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"kf_target\":"<<kft->FindClosestKF(target,2212)<<",\"kf_reference\":"<<kft->FindClosestKF(1000060120,2212)<<",\"reference_q_value\":"<<reference_q<<",\"optional_qshift\":0,\"outer_edges\":[";
  for(size_t i=0;i<outer_edges.size();++i){if(i)out<<',';out<<outer_edges[i];}out<<"],\"panel_nodes\":[";
  for(size_t i=0;i<panel_nodes.size();++i){if(i)out<<',';out<<panel_nodes[i];}out<<"],\"gauss_nodes\":[";
  for(size_t i=0;i<nodes.size();++i){if(i)out<<',';out<<nodes[i];}out<<"],\"gauss_weights\":[";
  for(size_t i=0;i<weights.size();++i){if(i)out<<',';out<<weights[i];}out<<"]}\n";
  out.flush();++count;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
