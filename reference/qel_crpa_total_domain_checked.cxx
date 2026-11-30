// Development-only fresh-process SuSAv2 QE observer. All values call GENIE.
#include <cmath>
#ifdef HEADING08_FIXED_RECTANGLE
#include <gsl/gsl_integration.h>
#endif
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
#include "Framework/Algorithm/AlgConfigPool.h"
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
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("qel_crpa_total_domain CONFIG INPUT NEW_OUTPUT [consumer:key=value]");
 const std::string config=argv[1];
 const std::set<std::string>allowed={"CRPA","HF","CRPASuSAv2Hybrid","HFSuSAv2Hybrid","CRPAPW","HFPW","CRPAPWSuSAv2Hybrid","HFPWSuSAv2Hybrid","SuSAv2Blend"};
 if(!allowed.count(config))throw std::runtime_error("Explicit named CRPA/HF/PW/blend configuration required");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("QE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();std::map<int,double>kf_overrides;
 for(int i=4;i<argc;++i){std::string token=argv[i];auto eq=token.rfind('=');auto colon=token.find(':');
  if(eq==std::string::npos||colon==std::string::npos||colon>eq)throw std::runtime_error("Malformed scoped override");
  std::string consumer=token.substr(0,colon),key=token.substr(colon+1,eq-colon-1),value=token.substr(eq+1);
  if(consumer=="cut")throw std::runtime_error("Weak microscopic profile has no configurable EM cut");
  if(consumer=="kf"){kf_overrides[std::stoi(key)]=std::stod(value);continue;}
  Registry*r=nullptr;
  if(consumer=="model")r=pool->FindRegistry("genie::SuSAv2QELPXSec",config);
  else if(consumer=="ckm")r=pool->CommonList("Param","CKM");
  else if(consumer=="shifter")r=pool->FindRegistry("genie::QvalueShifter","Default");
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
 out<<"],\"quadrature_profile\":\"weak_microscopic_hybrid_native_MECXSec_rectangle_QE_threshold_nested_GSL\"}\n";
 const int model_config=alg->GetConfig().GetInt("Model-Config");if(model_config<2||model_config>10)throw std::runtime_error("Only microscopic/PW/hybrid/blend profiles");
 const bool hybrid=model_config==4||model_config==5||model_config==8||model_config==9;
 const bool micro=model_config!=10,blend=hybrid||model_config==10;
 const auto*tensor_model=dynamic_cast<const SuSAv2QELHadronTensorModel*>(alg->SubAlg("HadronTensorAlg"));if(!tensor_model)throw std::runtime_error("Missing native tensor provider");
 auto removal_ion=[](int a){return a<=4?1000020040:a<9?1000030060:a<15?1000060120:a<22?1000080160:a<40?1000120240:a<56?1000180400:a<119?1000260560:a<206?1000501190:1000822080;};
 auto unique_edges=[](std::vector<double>x){std::sort(x.begin(),x.end());x.erase(std::unique(x.begin(),x.end()),x.end());return x;};
 const double qmax=alg->SubAlg("XSec-Integrator")->GetConfig().GetDouble("NSV-Q3Max");if(!std::isfinite(qmax)||qmax<=0)throw std::runtime_error("Invalid live total-domain limit");
 int target,probe,hit,cap;double energy,tolerance;size_t count=0;
#ifdef HEADING08_FIXED_RECTANGLE
 int slab, slabs, order;
 while(in>>target>>probe>>hit>>energy>>tolerance>>cap>>slab>>slabs>>order){
  if(slabs<1 || slab<0 || slab>=slabs || order<2 || order>32)
   throw std::runtime_error("Invalid fixed-rule slab or order");
  std::unique_ptr<gsl_integration_glfixed_table,decltype(&gsl_integration_glfixed_table_free)>
   weights(gsl_integration_glfixed_table_alloc(order),gsl_integration_glfixed_table_free);
  if(!weights)throw std::runtime_error("Unable to allocate fixed Gauss rule");
  auto integrate_fixed=[&](auto&& fn,double lo,double hi) {
   double sum=0.;
   for(int i=0;i<order;++i) {
    double node,weight;
    if(gsl_integration_glfixed_point(lo,hi,i,&node,&weight,weights.get())!=0)
     throw std::runtime_error("Invalid Gauss integration point");
    sum+=weight*fn(node);
   }
   return sum;
  };
#else
 while(in>>target>>probe>>hit>>energy>>tolerance>>cap){
#endif
  for(double x:{energy,tolerance})if(!std::isfinite(x))throw std::runtime_error("Nonfinite bin input");
  if(energy<=0||tolerance<=0||cap<1000||cap>5000000)throw std::runtime_error("Invalid bin profile");
  const int ap=std::abs(probe);if(ap!=12&&ap!=14&&ap!=16)throw std::runtime_error("Weak neutrino profile only");
  std::unique_ptr<Interaction>state(Interaction::QELCC(target,hit,probe,energy));const double mi=state->InitState().Probe()->Mass(),mf=state->FSPrimLepton()->Mass();if(mi!=0)throw std::runtime_error("Explicit massless incident profile");
  state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,energy,energy));if(!model->ValidProcess(state.get()))throw std::runtime_error("Invalid native process");
  const int a=(target/10)%1000,z=(target/10000)%1000,reference=a<15?1000060120:(a==40&&z==18?1000180400:1000080160);
  std::vector<HadronTensorType_t>kinds;const bool anti=probe<0;
  if(micro){
   if(model_config==2||model_config==4)kinds=anti?std::vector<HadronTensorType_t>{kHT_QE_CRPA_anu_Low,kHT_QE_CRPA_anu_Medium,kHT_QE_CRPA_anu_High}:std::vector<HadronTensorType_t>{kHT_QE_CRPA_Low,kHT_QE_CRPA_Medium,kHT_QE_CRPA_High};
   if(model_config==3||model_config==5)kinds=anti?std::vector<HadronTensorType_t>{kHT_QE_HF_anu_Low,kHT_QE_HF_anu_Medium,kHT_QE_HF_anu_High}:std::vector<HadronTensorType_t>{kHT_QE_HF_Low,kHT_QE_HF_Medium,kHT_QE_HF_High};
   if(model_config==6||model_config==8)kinds=anti?std::vector<HadronTensorType_t>{kHT_QE_CRPAPW_anu_Low,kHT_QE_CRPAPW_anu_Medium,kHT_QE_CRPAPW_anu_High}:std::vector<HadronTensorType_t>{kHT_QE_CRPAPW_Low,kHT_QE_CRPAPW_Medium,kHT_QE_CRPAPW_High};
   if(model_config==7||model_config==9)kinds=anti?std::vector<HadronTensorType_t>{kHT_QE_HFPW_anu_Low,kHT_QE_HFPW_anu_Medium,kHT_QE_HFPW_anu_High}:std::vector<HadronTensorType_t>{kHT_QE_HFPW_Low,kHT_QE_HFPW_Medium,kHT_QE_HFPW_High};
  }
  if(blend)kinds.push_back(anti&&a==40&&z==18?kHT_QE_SuSABlend_anu:kHT_QE_SuSABlend);
  std::vector<const TabulatedLabFrameHadronTensor*>tensors;for(auto kind:kinds){const auto*t=dynamic_cast<const TabulatedLabFrameHadronTensor*>(tensor_model->GetTensor(reference,kind));if(!t)throw std::runtime_error("Missing required tensor bank");tensors.push_back(t);}
  const double reference_q=utils::mec::Qvalue(reference,probe);double shift=alg->GetConfig().GetDouble("RFG-NucRemovalE@Pdg="+std::to_string(removal_ion(a)))-alg->GetConfig().GetDouble("RFG-NucRemovalE@Pdg="+std::to_string(removal_ion((reference/10)%1000)));
  if(shifter)shift+=(reference_q+shift)*shifter->Shift(state->InitState().Tgt());
  const bool above=state->PhaseSpace().IsAboveThreshold();const double threshold=state->PhaseSpace().Threshold(),hitmass=state->InitState().Tgt().HitNucP4Ptr()->M(),recoilmass=state->RecoilNucleon()->Mass();
  const double elower=energy<qmax?mf:std::sqrt(mf*mf+(energy-qmax)*(energy-qmax)),cosine_min=energy<qmax?-1.:std::sqrt(1-(qmax/energy)*(qmax/energy));
  const double cut=controls::kMinQ2Limit,extent=above?std::max(0.,energy-elower):0.,scale=1e10;
#ifdef HEADING08_FIXED_RECTANGLE
  const double lower=extent*slab/slabs,upper=extent*(slab+1)/slabs;
#else
  const double lower=0.,upper=extent;
#endif
  size_t calls=0,outer_calls=0,inner_panels=0;int status=0;double max_inner_error=0,outer_error=0,value=0;
  auto native_density=[&](double q0,double q3){
   if(++calls>static_cast<size_t>(cap))throw std::runtime_error("Explicit density evaluation cap exhausted");if(calls%100000==0)std::cout<<"Microscopic QE row "<<count<<" calls "<<calls<<std::endl;
   double tl,cosine,jac;if(utils::mec::GetTmuCostFromq0q3(q0,q3,energy,mf,tl,cosine,jac)!=0)return 0.;
   state->KinePtr()->SetKV(kKVTl,tl);state->KinePtr()->SetKV(kKVctl,cosine);state->KinePtr()->SetKV(kKVQ0,q0);state->KinePtr()->SetKV(kKVQ3,q3);
   const double v=model->XSec(state.get(),kPSTlctl)*jac*scale;if(!std::isfinite(v))throw std::runtime_error("Nonfinite native density");return v;
  };
  auto at_q0=[&](double q0){
   ++outer_calls;
   const double kf=std::sqrt(std::max(0.,(energy-q0)*(energy-q0)-mf*mf));
   double lo=std::max(std::abs(energy-kf),std::sqrt(q0*q0+cut));
   double hi=std::sqrt(std::max(0.,energy*energy+kf*kf-2*energy*kf*cosine_min));
#ifdef HEADING08_FIXED_RECTANGLE
   // Replicate only the proven zero guard of the linked source. An inactive
   // tensor bank has no interpolation knots in this source q0 interval.
   const auto* micro_table=micro?tensors[q0<.060?0:q0<.150?1:2]:nullptr;
   const auto* blend_table=blend?tensors.back():nullptr;
   const auto* lower_table=micro?micro_table:blend_table;
   const auto* upper_table=blend?blend_table:micro_table;
   if(q0-shift<lower_table->q0Min() || q0-shift>upper_table->q0Max())return 0.;
   lo=std::max(lo,lower_table->qMagMin());
   hi=std::min(hi,upper_table->qMagMax());
#endif
   if(hi<=lo)return 0.;
   std::vector<double>edges={lo,hi};
#ifdef HEADING08_FIXED_RECTANGLE
   for(auto*t:{micro_table,blend_table})if(t)
    for(double q:t->fqmagPoints)if(q>lo&&q<hi)edges.push_back(q);
#else
   for(auto*t:tensors)for(double q:t->fqmagPoints)if(q>lo&&q<hi)edges.push_back(q);
#endif
   edges=unique_edges(edges);double total=0,error=0;
#ifdef HEADING08_FIXED_RECTANGLE
   for(size_t i=1;i<edges.size();++i) {
    total+=integrate_fixed([&](double q3){return native_density(q0,q3);},edges[i-1],edges[i]);
    ++inner_panels;
   }
#else
   ROOT::Math::Functor1D fn([&](double q3){return native_density(q0,q3);});for(size_t i=1;i<edges.size();++i){ROOT::Math::Integrator ig(fn,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,tolerance*.1,10000);total+=ig.Integral(edges[i-1],edges[i]);error+=ig.Error();status=std::max(status,ig.Status());++inner_panels;}
#endif
   if(!std::isfinite(total)||!std::isfinite(error))throw std::runtime_error("Nonfinite inner quadrature");max_inner_error=std::max(max_inner_error,error);return total;
  };
  std::vector<double>outer_edges={lower,upper};if(upper>lower){
   auto append=[&](double q0){if(q0>lower&&q0<upper)outer_edges.push_back(q0);};if(micro){append(.060);append(.150);}if(hybrid&&alg->GetConfig().GetInt("Blend-Mode")==1){append(alg->GetConfig().GetDouble("q0-Blend-Start"));append(alg->GetConfig().GetDouble("q0-Blend-End"));}
   std::vector<double>radii;
   for(size_t i=0;i<tensors.size();++i) {
    auto*t=tensors[i];
    for(double q0:t->fq0Points) {
     const double live=q0+shift;
#ifdef HEADING08_FIXED_RECTANGLE
     const size_t selected=live<.060?0:live<.150?1:2;
     if(micro && i<3 && i!=selected) continue;
#endif
     append(live);
    }
    radii.push_back(t->qMagMin());radii.push_back(t->qMagMax());
   }
   for(double q:radii){if(q*q>cut)append(std::sqrt(q*q-cut));for(double sign:{-1.,1.}){double kf=energy+sign*q;if(kf>=0)append(energy-std::sqrt(kf*kf+mf*mf));}}
#ifdef HEADING08_FIXED_RECTANGLE
   for(auto*t:tensors)for(double q:t->fqmagPoints)
    if(q*q>cut)append(std::sqrt(q*q-cut));
   // Intersections of the weak Q² floor with both fixed lepton-angle edges.
   // Eq. sqrt(mf²+p²)=d+c*p uses the positive-energy branch before squaring.
   const double d=(mf*mf+cut)/(2*energy),c0=mf*mf-d*d;
   for(double cosine:{1.,cosine_min}) {
    const double a0=1-cosine*cosine,b0=d*cosine;
    auto contact=[&](double p) {
     if(p>=0 && d+cosine*p>0)append(energy-std::hypot(mf,p));
    };
    if(a0==0.) {
     if(b0!=0.)contact(c0/(2*b0));
    } else if(b0*b0>=a0*c0) {
     const double root=b0+std::copysign(std::sqrt(b0*b0-a0*c0),b0);
     contact(root/a0);
     if(root!=0.)contact(c0/root);
    }
   }
#endif
   // Cell/rectangle crossings partition the adaptive domain; native density
   // independently retains every selected tensor guard and routing veto.
   for(auto*t:tensors)for(double q:t->fqmagPoints)for(double c:{1.,cosine_min}){const double disc=q*q-energy*energy*(1-c*c);if(disc>=0)for(double sign:{-1.,1.}){double k=energy*c+sign*std::sqrt(disc);if(k>=0)append(energy-std::sqrt(k*k+mf*mf));}}
   outer_edges=unique_edges(outer_edges);
#ifdef HEADING08_FIXED_RECTANGLE
   for(size_t i=1;i<outer_edges.size();++i)
    value+=integrate_fixed(at_q0,outer_edges[i-1],outer_edges[i]);
#else
   ROOT::Math::Functor1D fn(at_q0);for(size_t i=1;i<outer_edges.size();++i){ROOT::Math::Integrator ig(fn,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,tolerance,10000);value+=ig.Integral(outer_edges[i-1],outer_edges[i]);outer_error+=ig.Error();status=std::max(status,ig.Status());}
#endif
  }
  const double error=outer_error+std::max(0.,upper-lower)*max_inner_error;if(!std::isfinite(value)||!std::isfinite(error))throw std::runtime_error("Nonfinite total quadrature");if(error>std::max(1e-18,tolerance*std::abs(value)))status=std::max(status,4);
  out<<"{";
#ifdef HEADING08_FIXED_RECTANGLE
  out<<"\"q0_lower\":"<<lower<<",\"q0_upper\":"<<upper<<",\"fixed_order\":"<<order<<",\"error_estimate_available\":false,";
#endif
  out<<"\"value\":"<<value/scale<<",\"error_estimate\":"<<error/scale<<",\"status\":"<<status<<",\"evaluations\":"<<calls<<",\"calls\":"<<calls<<",\"cap\":"<<cap<<",\"relative_tolerance\":"<<tolerance<<",\"outer_calls\":"<<outer_calls<<",\"inner_panels\":"<<inner_panels<<",\"native_threshold\":"<<threshold<<",\"above_threshold\":"<<(above?"true":"false")<<",\"hit_mass\":"<<hitmass<<",\"recoil_mass\":"<<recoilmass<<",\"q3max\":"<<qmax<<",\"lepton_energy_lower\":"<<elower<<",\"cosine_lower\":"<<cosine_min<<",\"scaled_absolute_tolerance\":1e-18,\"integrand_scale\":"<<scale<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"reference_tensor_pdg\":"<<reference<<",\"kf_target\":"<<kft->FindClosestKF(target,2212)<<",\"kf_reference\":"<<kft->FindClosestKF(reference,2212)<<",\"reference_q_value\":"<<reference_q<<",\"optional_qshift\":"<<(shifter?shifter->Shift(state->InitState().Tgt()):0.)<<"}\n";out.flush();std::cout<<"Microscopic QE total-domain checkpoint "<<++count<<" value "<<value/scale<<" status "<<status<<" calls "<<calls<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
