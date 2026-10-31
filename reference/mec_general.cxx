// Development-only direct native MEC oracle: one immutable configuration/process.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpaceCuts.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/Multinucleon/XSection/MECUtils.h"
#include "Physics/Common/XSecScaleI.h"
#include "Physics/Common/QvalueShifter.h"
#include "Physics/NuclearState/FermiMomentumTablePool.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

int main(int argc, char**argv) try {
  if(argc!=4)throw std::runtime_error("usage: mec_general OVERRIDES.tsv POINTS.txt OUTPUT.jsonl");
  if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");
  run->SetEventGeneratorList("MEC");run->EnableBareXSecPreCalc(false);run->BuildTune();
  auto *pool=AlgConfigPool::Instance();
  std::ifstream overrides(argv[1]);std::string line;
  if(!overrides)throw std::runtime_error("Missing override file");
  while(std::getline(overrides,line)) {
    if(line.empty())continue;
    std::istringstream row(line);std::string consumer,key,type,value;
    if(!std::getline(row,consumer,'\t')||!std::getline(row,key,'\t')||!std::getline(row,type,'\t')||!std::getline(row,value))throw std::runtime_error("Bad scoped override");
    if(consumer=="cut") {
      if(key!="EM-Q2-min"||type!="double")throw std::runtime_error("Unknown cut override");
      KPhaseSpaceCuts::Instance()->SetQ2MinOverride(std::stod(value));continue;
    }
    Registry *r=nullptr;
    if(consumer=="model")r=pool->FindRegistry("genie::SuSAv2MECPXSec","Default");
    else if(consumer=="ckm")r=pool->CommonList("Param","CKM");
    else if(consumer=="shifter")r=pool->FindRegistry("genie::QvalueShifter","Default");
    else if(consumer=="scaler")r=pool->FindRegistry("genie::MECScaleVsW","Default");
    else if(consumer=="tensor")r=pool->FindRegistry("genie::SuSAv2MECHadronTensorModel","Default");
    else throw std::runtime_error("Unknown consumer: "+consumer);
    if(!r)throw std::runtime_error("Missing registry");
    r->UnLock();r->InhibitItemLocks();
    if(type=="double")r->Set(key,std::stod(value));
    else if(type=="int")r->Set(key,std::stoi(value));
    else if(type=="string")r->Set(key,value);
    else if(type=="alg") {
      auto slash=value.find('/');if(slash==std::string::npos)throw std::runtime_error("Bad algorithm override");
      r->Set(key,RgAlg(value.substr(0,slash),value.substr(slash+1)));
    } else throw std::runtime_error("Unknown override type");
    r->RestoreItemLocks();r->Lock();
  }
  const auto *alg=AlgFactory::Instance()->GetAlgorithm("genie::SuSAv2MECPXSec","Default");
  const auto *model=dynamic_cast<const XSecAlgorithmI*>(alg);
  if(!model)throw std::runtime_error("MEC model unavailable");
  const auto *scaler=alg->GetConfig().Exists("MECScaleAlg")?dynamic_cast<const XSecScaleI*>(alg->SubAlg("MECScaleAlg")):nullptr;
  const auto *shifter=alg->GetConfig().Exists("QvalueShifterAlg")?dynamic_cast<const QvalueShifter*>(alg->SubAlg("QvalueShifterAlg")):nullptr;
  const std::string kfname=alg->GetConfig().GetString("FermiMomentumTable");
  const auto *kft=FermiMomentumTablePool::Instance()->GetTable(kfname);
  std::ifstream in(argv[2]);std::ofstream out(argv[3]);out<<std::setprecision(17);
  if(!in)throw std::runtime_error("Missing point file");
  out<<"{\"algorithm\":\"genie::SuSAv2MECPXSec\",\"registry\":";registry(out,alg->GetConfig());
  out<<",\"tensor_registry\":";registry(out,alg->SubAlg("HadronTensorAlg")->GetConfig());
  out<<",\"integrator_registry\":";registry(out,alg->SubAlg("NumericalIntegrationAlg")->GetConfig());
  out<<",\"ckm_registry\":";registry(out,*pool->CommonList("Param","CKM"));
  if(scaler){out<<",\"scaler_registry\":";registry(out,scaler->GetConfig());}
  if(shifter){out<<",\"shifter_registry\":";registry(out,shifter->GetConfig());}
  out<<",\"alpha\":"<<constants::kAem<<",\"gf\":"<<constants::kGF<<",\"em_q2_min\":"<<KPhaseSpace::GetQ2MinEM()
     <<",\"kf_table\":"<<quote(kfname)<<",\"mean_nucleon_mass\":"<<.5*(PDGLibrary::Instance()->Find(2212)->Mass()+PDGLibrary::Instance()->Find(2112)->Mass())
     <<",\"resolved_common_param\":"<<quote(utils::xml::GetXMLFilePath("CommonParam.xml"))<<",\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
  out<<"]}\n";
  int target,probe,coordinate;double energy,x,y,weight;size_t count=0;double integral=0;
  while(in>>target>>probe>>energy>>x>>y>>weight>>coordinate) {
    if(probe!=11 && std::abs(probe)!=12 && std::abs(probe)!=14 && std::abs(probe)!=16)throw std::runtime_error("Unsupported probe");
    if(!std::isfinite(energy)||energy<=0||!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(weight))throw std::runtime_error("Invalid numeric row");
    std::unique_ptr<Interaction> interaction(probe==11?Interaction::MECEM(target,probe,energy):Interaction::MECCC(target,probe,energy));
    const double mi=interaction->InitState().Probe()->Mass(),mf=interaction->FSPrimLepton()->Mass();
    interaction->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,std::sqrt(std::max(0.,energy*energy-mi*mi)),energy));
    double tl=x,cosine=y,jac=1.;bool allowed=true;
    if(coordinate==1)allowed=utils::mec::GetTmuCostFromq0q3(x,y,energy,mf,tl,cosine,jac)==0;
    else if(coordinate!=0)throw std::runtime_error("Unknown coordinate");
    double q0=-999,q3=-999,value=0;
    if(allowed) {
      utils::mec::Getq0q3FromTlCostl(tl,cosine,energy,mf,q0,q3);
      interaction->KinePtr()->SetKV(kKVTl,tl);interaction->KinePtr()->SetKV(kKVctl,cosine);
      interaction->KinePtr()->SetKV(kKVQ0,q0);interaction->KinePtr()->SetKV(kKVQ3,q3);
      value=model->XSec(interaction.get(),kPSTlctl);
    }
    if(!std::isfinite(value))throw std::runtime_error("Nonfinite native MEC value");
    integral+=weight*jac*value;
    out<<"{\"target\":"<<target<<",\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"input_x\":"<<x<<",\"input_y\":"<<y
       <<",\"coordinate\":"<<coordinate<<",\"kinetic\":"<<tl<<",\"cosine\":"<<cosine<<",\"q0\":"<<q0<<",\"q3\":"<<q3
       <<",\"incident_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"kf_target\":"<<kft->FindClosestKF(target,2212)
       <<",\"kf_reference\":"<<kft->FindClosestKF(1000060120,2212)<<",\"reference_q_value\":"<<utils::mec::Qvalue(1000060120,probe)
       <<",\"value\":"<<value<<",\"jacobian\":"<<jac<<",\"weight\":"<<weight<<",\"conversion_allowed\":"<<(allowed?"true":"false")
       <<",\"optional_scale\":"<<(scaler&&allowed?scaler->GetScaling(*interaction):1.)
       <<",\"optional_qshift\":"<<(shifter?shifter->Shift(interaction->InitState().Tgt()):0.)<<"}\n";
    if(++count%250==0){out.flush();std::cout<<"MEC native progress: "<<count<<" points\n"<<std::flush;}
  }
  if(!in.eof()||!out)throw std::runtime_error("Input/output failure");
  out<<"{\"weighted_integral\":"<<integral<<",\"points\":"<<count<<"}\n";
  std::cout<<"MEC native complete: "<<count<<" points\n";
  return 0;
} catch(const std::exception&error){std::cerr<<error.what()<<'\n';return 2;}
