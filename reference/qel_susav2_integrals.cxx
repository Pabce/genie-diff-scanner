// Development-only fresh-process SuSAv2 QE observer. All values call GENIE.
#include <cmath>
#include <Math/Functor.h>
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
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("qel_susav2_integrals CONFIG INPUT NEW_OUTPUT [consumer:key=value]");
 const std::string config=argv[1];
 if(config!="SuSAv2"&&config!="Default")throw std::runtime_error("Initial observer only named SuSAv2 or failed Default diagnostic");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("QE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();std::map<int,double>kf_overrides;
 for(int i=4;i<argc;++i){std::string token=argv[i];auto eq=token.rfind('=');auto colon=token.find(':');
  if(eq==std::string::npos||colon==std::string::npos||colon>eq)throw std::runtime_error("Malformed scoped override");
  std::string consumer=token.substr(0,colon),key=token.substr(colon+1,eq-colon-1),value=token.substr(eq+1);
  if(consumer=="cut"){if(key!="EM-Q2-min")throw std::runtime_error("Unknown cut");KPhaseSpaceCuts::Instance()->SetQ2MinOverride(std::stod(value));continue;}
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
 int target,probe,hit,cap;double energy,q0lo,q0hi,q3lo,q3hi,tolerance;size_t count=0;
 while(in>>target>>probe>>hit>>energy>>q0lo>>q0hi>>q3lo>>q3hi>>tolerance>>cap){
  for(double x:{energy,q0lo,q0hi,q3lo,q3hi,tolerance})if(!std::isfinite(x))throw std::runtime_error("Nonfinite bin input");
  if(energy<=0||q0lo<0||q0hi<q0lo||q3lo<0||q3hi<q3lo||tolerance<=0||cap<1000||cap>2000000)throw std::runtime_error("Invalid bin profile");
  const int ap=std::abs(probe);bool em=probe==11;if(!em&&ap!=12&&ap!=14&&ap!=16)throw std::runtime_error("Unsupported probe");
  std::unique_ptr<Interaction>state(em?Interaction::QELEM(target,hit,probe,energy):Interaction::QELCC(target,hit,probe,energy));
  const double mi=state->InitState().Probe()->Mass(),mf=state->FSPrimLepton()->Mass();
  state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,std::sqrt(std::max(0.,energy*energy-mi*mi)),energy));
  if(!model->ValidProcess(state.get()))throw std::runtime_error("Invalid native QE process");
  const double scale=em?1.:1e10;size_t calls=0;
  auto integrand=[&](const double*point){
   const double q0=point[0],q3=point[1];double tl,cosine,jac;
   ++calls;if(calls%100000==0)std::cout<<"SuSAv2 QE adaptive row "<<count<<" calls "<<calls<<'\n'<<std::flush;
   if(utils::mec::GetTmuCostFromq0q3(q0,q3,energy,mf,tl,cosine,jac)!=0)return 0.;
   state->KinePtr()->SetKV(kKVTl,tl);state->KinePtr()->SetKV(kKVctl,cosine);state->KinePtr()->SetKV(kKVQ0,q0);state->KinePtr()->SetKV(kKVQ3,q3);
   const double density=model->XSec(state.get(),kPSTlctl);double value=density*jac*scale;
   if(!std::isfinite(value))throw std::runtime_error("Nonfinite native QE integrand");return value;
  };
  ROOT::Math::Functor function(integrand,2);ROOT::Math::AdaptiveIntegratorMultiDim integral(function,1e-16,tolerance,cap);integral.SetMinPts(1000);
  double lo[2]={q0lo,q3lo},hi[2]={q0hi,q3hi},value=0,error=0;int status=0,evaluations=0;
  if(q0hi>q0lo&&q3hi>q3lo){value=integral.Integral(lo,hi)/scale;error=integral.Error()/scale;status=integral.Status();evaluations=integral.NEval();if(evaluations>=cap)status=std::max(status,4);}
  out<<"{\"value\":"<<value<<",\"error_estimate\":"<<error<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"calls\":"<<calls<<",\"cap\":"<<cap<<",\"relative_tolerance\":"<<tolerance<<",\"scaled_absolute_tolerance\":1e-16,\"integrand_scale\":"<<scale<<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"kf_target\":"<<kft->FindClosestKF(target,2212)<<",\"kf_reference\":"<<kft->FindClosestKF(1000060120,2212)<<",\"reference_q_value\":"<<utils::mec::Qvalue(1000060120,probe)<<",\"optional_qshift\":"<<(shifter?shifter->Shift(state->InitState().Tgt()):0.)<<"}\n";
  out.flush();std::cout<<"SuSAv2 QE adaptive checkpoint "<<++count<<" value "<<value<<" status "<<status<<" evaluations "<<evaluations<<'\n'<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete I/O");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
