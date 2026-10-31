// Development-only adapter. GENIE is never loaded by production predictions.
// One invocation has one immutable tune/override vector; use the Python runner.
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <vector>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/GEVGDriver.h"
#include "Framework/EventGen/EventGeneratorI.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/EventGen/InteractionList.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Interaction/KPhaseSpaceCuts.h"
#include "Framework/Interaction/KPhaseSpace.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

int main(int argc, char **argv) try {
  if(argc!=11) throw std::runtime_error("usage: inclusive_oracle OUT TUNE LIST TARGET PROBE ENERGY POINTS OVERRIDES Q2CUT XMLNAMES");
  if(std::ifstream(argv[1]).good()) throw std::runtime_error("Output exists");
  const int target=std::stoi(argv[4]),probe=std::stoi(argv[5]);
  const double energy=std::stod(argv[6]),cut=std::stod(argv[9]);
  auto *run=RunOpt::Instance();run->SetTuneName(argv[2]);run->SetEventGeneratorList(argv[3]);
  run->EnableBareXSecPreCalc(false);run->BuildTune();
  if(cut>=0)KPhaseSpaceCuts::Instance()->SetQ2MinOverride(cut);
  auto *pool=AlgConfigPool::Instance();
  // Tab-separated registry scope/key/type/value, applied before physics construction.
  std::ifstream overrides(argv[8]);std::string line;
  if(!overrides)throw std::runtime_error("Missing overrides file");
  while(std::getline(overrides,line)) {
    if(line.empty())continue;
    std::istringstream row(line);std::string scope,key,type,value;
    if(!std::getline(row,scope,'\t')||!std::getline(row,key,'\t')||!std::getline(row,type,'\t')||!std::getline(row,value))
      throw std::runtime_error("Malformed override");
    auto *r=pool->FindRegistry(scope);
    if(!r||!r->Exists(key))throw std::runtime_error("Unknown registry/key: "+scope+"/"+key);
    r->UnLock();r->InhibitItemLocks();
    if(type=="double"&&r->ItemType(key)==kRgDbl)r->Set(key,std::stod(value));
    else if(type=="int"&&r->ItemType(key)==kRgInt)r->Set(key,std::stoi(value));
    else if(type=="bool"&&r->ItemType(key)==kRgBool&&(value=="0"||value=="1"))r->Set(key,value=="1");
    else if(type=="string"&&r->ItemType(key)==kRgStr)r->Set(key,value);
    else throw std::runtime_error("Override type mismatch");
    r->RestoreItemLocks();r->Lock();
  }
  const double legacy_cut=KPhaseSpace::GetQ2MinEM();
  // Several pinned EM kernels (including Rosenbluth and SuSAv2) read the
  // legacy common registry rather than KPhaseSpaceCuts. Never silently label
  // a service-only override as an applied physics cut. A different legacy cut
  // needs an explicit source-locked common-registry/overlay profile.
  if(cut>=0&&std::abs(legacy_cut-cut)>1e-14)
    throw std::runtime_error("Requested EM Q2 cut is not applied by the legacy physics reader: requested="+
                             std::to_string(cut)+", legacy="+std::to_string(legacy_cut));
  auto *pdg=PDGLibrary::Instance()->Find(probe);
  if(!pdg||!std::isfinite(energy)||energy<=pdg->Mass())throw std::runtime_error("Invalid probe/energy");
  const double mass=pdg->Mass();TLorentzVector beam(0,0,std::sqrt(energy*energy-mass*mass),energy);
  InitialState init(target,probe);init.SetProbeP4(beam);
  GEVGDriver driver;driver.SetEventGeneratorList(argv[3]);driver.Configure(init);
  auto *ilist=driver.Interactions();if(!ilist)throw std::runtime_error("No interaction list");
  std::vector<const XSecAlgorithmI*> algorithms;
  std::vector<bool> hybrid_forced_q2;
  std::vector<std::string> selected_names;
  std::ofstream out(argv[1]);out<<std::setprecision(17);
  out<<"{\"schema_version\":1,\"tune\":"<<quote(argv[2])<<",\"generator_list\":"<<quote(argv[3])
     <<",\"target\":"<<target<<",\"probe\":"<<probe<<",\"energy_GeV\":"<<energy
     <<",\"probe_mass_GeV\":"<<mass<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())
     <<",\"legacy_em_q2_min_GeV2\":"<<legacy_cut<<",\"requested_em_q2_min_GeV2\":";
  if(cut>=0)out<<cut;else out<<"null";
  out<<",\"em_cut_application\":"<<quote(cut>=0?"service_override_and_legacy_reader_agree":"native_configuration_no_override")
     <<",\"interaction_bits_policy\":\"native_no_skip_bits\",\"interactions\":[";
  for(size_t n=0;n<ilist->size();++n) {
    const auto *i=(*ilist)[n];auto *g=driver.FindGenerator(i);
    if(!g)throw std::runtime_error("Interaction has no generator");
    const auto *x=g->CrossSectionAlg();if(!x)throw std::runtime_error("No cross-section algorithm");
    algorithms.push_back(x);if(n)out<<',';
    const auto &config=x->GetConfig();
    const std::string hybrid_key="XSecAlg@Interaction="+i->AsString();
    const bool hybrid=x->Id().Name()=="genie::HybridXSecAlgorithm";
    const Algorithm *selected=x;
    const Algorithm *default_child=hybrid&&config.Exists("DefaultXSecAlg")?x->SubAlg("DefaultXSecAlg"):nullptr;
    if(hybrid)selected=config.Exists(hybrid_key)?x->SubAlg(hybrid_key):default_child;
    const bool forced=hybrid&&selected&&selected!=default_child;
    hybrid_forced_q2.push_back(forced);
    selected_names.push_back(selected?selected->Id().Name():"");
    // ValidProcess triggers the native lazy branch selection too. The explicit
    // selected metadata follows the pinned HybridXSecAlgorithm registry rule.
    const bool process_ok=x->ValidProcess(i);
    out<<"{\"index\":"<<n<<",\"interaction\":"<<quote(i->AsString())
       <<",\"algorithm\":"<<quote(x->Id().Name())<<",\"config\":"<<quote(x->Id().Config())
       <<",\"hit_pdg\":"<<i->InitState().Tgt().HitNucPdg()
       <<",\"valid_process\":"<<(process_ok?"true":"false")
       <<",\"selected_algorithm\":"<<quote(selected?selected->Id().Name():"")
       <<",\"selected_config\":"<<quote(selected?selected->Id().Config():"")
       <<",\"hybrid_forces_Q2_measure\":"<<(forced?"true":"false")
       <<",\"selected_registry\":";if(selected)registry(out,selected->GetConfig());else out<<"null";
    out<<",\"registry\":";registry(out,x->GetConfig());out<<'}';
  }
  out<<"],\"points\":[";
  std::ifstream points(argv[7]);if(!points)throw std::runtime_error("Missing points file");
  bool first=true;size_t count=0;
  while(std::getline(points,line)) {
    if(line.empty())continue;
    std::istringstream row(line);size_t index;std::string phase;double a=0,b=0;
    if(!(row>>index>>phase>>a>>b)||index>=ilist->size()||!std::isfinite(a)||!std::isfinite(b))
      throw std::runtime_error("Malformed point or bad interaction index");
    std::string extra;if(row>>extra)throw std::runtime_error("Extra point field");
    Interaction state(*(*ilist)[index]);state.InitStatePtr()->SetProbeP4(beam);
    auto *k=state.KinePtr();KinePhaseSpace_t ps=kPSNull;
    if(phase=="Q2"){k->SetQ2(a);ps=kPSQ2fE;}
    else if(phase=="y"){k->Sety(a);ps=kPSyfE;}
    else if(phase=="WQ2"){
      k->SetW(a);k->SetQ2(b);ps=kPSWQ2fE;
      const double M=state.InitState().Tgt().HitNucMass(),nu=(a*a-M*M+b)/(2*M);
      if(M<=0||nu==0)throw std::runtime_error("Undefined W,Q2 to x,y conversion");
      k->Setx(b/(2*M*nu));k->Sety(nu/energy);
    }
    else if(phase=="xy"){
      k->Setx(a);k->Sety(b);ps=kPSxyfE;
      const double M=state.InitState().Tgt().HitNucMass(),q2=2*M*energy*a*b;
      const double w2=M*M+2*M*energy*b-q2;
      if(M<=0||w2<0)throw std::runtime_error("Undefined x,y to W,Q2 conversion");
      k->SetQ2(q2);k->SetW(std::sqrt(w2));
    }
    else if(phase=="Tlctl"){k->SetKV(kKVTl,a);k->SetKV(kKVctl,b);ps=kPSTlctl;}
    else if(phase!="total")throw std::runtime_error("Unsupported coordinate contract");
    const auto *x=algorithms[index];const auto name=selected_names[index];
    std::string status="ok";double value=0;
    const bool valid_process=x->ValidProcess(&state);
    // These classes do not supply an ordinary differential physics calculation.
    const bool placeholder=name=="genie::MartiniEricsonChanfrayMarteauMECPXSec2016";
    const bool outside=name=="genie::DummyHNLPXSec"||name=="genie::DummyPXSec"||name=="genie::NNBarOscDummyPXSec";
    const bool total_only=name=="genie::evtlib::EvtLibPXSec";
    if(hybrid_forced_q2[index]&&phase!="Q2"&&phase!="total")status="unsupported_measure_hybrid_forces_Q2";
    else if(placeholder)status="native_placeholder";
    else if(outside)status="outside_inclusive_scope";
    else if(total_only&&phase!="total")status="total_only";
    else if(!valid_process)status="native_invalid_process";
    else {
      value=(phase=="total"?x->Integral(&state):x->XSec(&state,ps))/units::nb;
      if(!std::isfinite(value))status="nonfinite_native_result";
      else if(value==0)status="native_zero_unclassified";
    }
    if(!first)out<<',';first=false;
    out<<"{\"interaction_index\":"<<index<<",\"phase_space\":"<<quote(phase)
       <<",\"coordinates\":["<<a<<','<<b<<"],\"status\":"<<quote(status)
       <<",\"valid_process\":"<<(valid_process?"true":"false")
       <<",\"value_nb_native_measure\":";
    if(status=="ok"||status=="native_zero_unclassified")out<<value;else out<<"null";
    out<<'}';
    if(++count%100==0){out.flush();std::cout<<"Evaluated "<<count<<" native points\n"<<std::flush;}
  }
  out<<"],\"resolved_xml\":{";first=true;
  std::ifstream names(argv[10]);if(!names)throw std::runtime_error("Missing XML names");
  while(std::getline(names,line)) {
    if(line.empty())continue;auto path=utils::xml::GetXMLFilePath(line);
    if(path.empty())continue;if(!first)out<<',';first=false;out<<quote(line)<<':'<<quote(path);
  }
  out<<"},\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t n=0;n<_dyld_image_count();++n){if(n)out<<',';out<<quote(_dyld_get_image_name(n));}
#endif
  out<<"],\"limitations\":[\"root registries are not a dynamic read trace\",\"zero results require family-specific physical-domain classification\",\"only declared coordinate transforms are supported\"]}\n";
  out.flush();if(!out)throw std::runtime_error("Output write failure");
  std::cout<<"ORACLE COMPLETE: "<<ilist->size()<<" interactions, "<<count<<" points\n";
  return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 2;}
