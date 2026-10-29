// Development-only adapter: inspect the public GENIE APIs without changing GENIE.
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <TLorentzVector.h>
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/GEVGDriver.h"
#include "Framework/EventGen/EventGeneratorI.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/EventGen/InteractionList.h"
#include "Framework/EventGen/InteractionListGeneratorI.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/Interaction/KPhaseSpaceCuts.h"
#include "Framework/Conventions/Units.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

using namespace genie;
std::string quote(const std::string &s) {
  std::ostringstream o; o << '"';
  for (unsigned char c:s) {
    if(c=='"' || c=='\\') o << '\\' << c;
    else if(c<32) o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
    else o << c;
  }
  o << '"'; return o.str();
}
void registry(std::ostream &o, const Registry &r) {
  o << '{'; bool first=true;
  for (const auto &kv:r.GetItemMap()) {
    if(!first)o << ','; first=false;
    const auto &k=kv.first; auto t=r.ItemType(k);
    o << quote(k) << ":{\"type\":" << quote(RgType::AsString(t)) << ",\"value\":";
    switch(t) {
      case kRgBool:o << (r.GetBool(k)?"true":"false");break;
      case kRgInt:o << r.GetInt(k);break;
      case kRgDbl:if(!std::isfinite(r.GetDouble(k)))throw std::runtime_error("Nonfinite registry value");o << r.GetDouble(k);break;
      case kRgStr:o << quote(r.GetString(k));break;
      case kRgAlg:{auto a=r.GetAlg(k);o << "{\"name\":" << quote(a.name) << ",\"config\":" << quote(a.config) << '}';break;}
      default:o << "null,\"export_status\":\"opaque_ROOT_object\"";
    }
    o << '}';
  }
  o << '}';
}
struct Graph {
  std::vector<const Algorithm*> nodes;
  std::map<const Algorithm*,size_t> seen;
  struct Edge {size_t parent,child;std::string key;};
  std::vector<Edge> edges;
  size_t add(const Algorithm *a, bool recurse=true) {
    if(!a)throw std::runtime_error("Null algorithm");
    if(seen.count(a))return seen.at(a);
    size_t id=nodes.size();seen[a]=id;nodes.push_back(a);
    const auto &r=a->GetConfig();
    if(recurse)for(const auto &kv:r.GetItemMap()) {
      if(r.ItemType(kv.first)!=kRgAlg)continue;
      // Alternative hybrid branches are configured, but not active for this
      // nuclear profile. Preserve declarations without instantiating them.
      if(kv.first.find("XSecAlg@Interaction=")==0)continue;
      auto *child=a->SubAlg(kv.first);
      auto cid=add(child);edges.push_back({id,cid,kv.first});
    }
    return id;
  }
};

int main(int argc,char **argv) try {
  if(argc<5)throw std::runtime_error("usage: export_genie_runtime OUTPUT TUNE TARGET ENERGY [KEY=DOUBLE ...]");
  const std::string output=argv[1],tune=argv[2];
  const int target=std::stoi(argv[3]); const double energy=std::stod(argv[4]);
  if(!(energy>0.000511 && std::isfinite(energy)))throw std::runtime_error("Invalid beam energy");
  if(std::ifstream(output).good())throw std::runtime_error("Output already exists");
  std::map<std::string,double> overrides;
  double cut_override=-1.;
  for(int n=5;n<argc;++n) {
    std::string s=argv[n];auto eq=s.find('=');
    if(eq==std::string::npos)throw std::runtime_error("Expected KEY=DOUBLE");
    size_t used=0; double value=std::stod(s.substr(eq+1),&used);
    if(!std::isfinite(value)||used!=s.size()-eq-1||eq==0)throw std::runtime_error("Invalid override");
    if(s.substr(0,eq)=="--em-q2-min") {if(value<0||cut_override>=0)throw std::runtime_error("Invalid/duplicate Q2 cut");cut_override=value;}
    else if(!overrides.emplace(s.substr(0,eq),value).second)throw std::runtime_error("Duplicate override");
  }
  auto *run=RunOpt::Instance();run->SetTuneName(tune);run->SetEventGeneratorList("EM");
  run->EnableBareXSecPreCalc(false);run->BuildTune();
  if(cut_override>=0)KPhaseSpaceCuts::Instance()->SetQ2MinOverride(cut_override);
  auto *pool=AlgConfigPool::Instance();
  auto *tunable=pool->CommonList("Param","Tunable");
  if(!tunable)throw std::runtime_error("Missing Tunable registry");
  tunable->UnLock();tunable->InhibitItemLocks();
  for(auto &kv:overrides)tunable->Set(kv.first,kv.second);
  tunable->RestoreItemLocks();tunable->Lock();
  // Overrides precede all physics-algorithm construction; each invocation is
  // a fresh process so GENIE caches cannot carry values from another vector.
  InitialState init(target,11);
  TLorentzVector beam(0,0,std::sqrt(energy*energy-0.00051099895*0.00051099895),energy);
  init.SetProbeP4(beam);
  GEVGDriver driver;driver.SetEventGeneratorList("EM");driver.Configure(init);
  const auto *ilist=driver.Interactions();
  if(!ilist||ilist->empty())throw std::runtime_error("No interactions");
  Graph graph;
  std::ostringstream interactions,probes;interactions << std::setprecision(17);probes << std::setprecision(17);
  bool first=true,first_probe=true;
  size_t index=0;
  for(const auto *i:*ilist) {
    const auto *g=driver.FindGenerator(i);if(!g)throw std::runtime_error("No event generator");
    bool new_generator=!graph.seen.count(g);
    auto gid=graph.add(g,false);auto *x=g->CrossSectionAlg();auto xid=graph.add(x);
    if(new_generator) {
      graph.edges.push_back({gid,xid,"resolved_CrossSectionAlg"});
      auto lid=graph.add(g->IntListGenerator());
      graph.edges.push_back({gid,lid,"ILstGen"});
    }
    if(!first)interactions << ',';first=false;
    std::string process=i->ProcInfo().IsQuasiElastic()?"QE":i->ProcInfo().IsMEC()?"MEC":i->ProcInfo().IsResonant()?"RES":"DIS";
    interactions << "{\"index\":" << index << ",\"interaction\":" << quote(i->AsString())
      << ",\"process\":" << quote(process) << ",\"hit_pdg\":" << i->InitState().Tgt().HitNucPdg()
      << ",\"generator_node\":" << gid << ",\"xsec_node\":" << xid
      << ",\"service_q2_min\":" << KPhaseSpaceCuts::Instance()->Q2MinCut(i,0.) << '}';
    // Diagnostic direct-model probes, NOT folded nuclear predictions.
    const std::vector<double> coordinates=(process=="QE"||process=="MEC")?
      std::vector<double>{energy-0.12,energy-0.35}:std::vector<double>{1.232,1.5,1.69,1.705,1.9};
    for(double coord:coordinates) {
      Interaction state(*i);state.InitStatePtr()->SetProbeP4(beam);state.SetBit(kISkipKinematicChk);
      KinePhaseSpace_t ps;
      if(process=="QE"||process=="MEC") {
        state.KinePtr()->SetKV(kKVTl,coord-0.00051099895);state.KinePtr()->SetKV(kKVctl,0.96);ps=kPSTlctl;
      } else {
        state.KinePtr()->SetW(coord);state.KinePtr()->SetQ2(0.3);ps=kPSWQ2fE;
        const double mass=state.InitState().Tgt().HitNucMass();
        const double nu=(coord*coord-mass*mass+0.3)/(2*mass);
        state.KinePtr()->Setx(0.3/(2*mass*nu));state.KinePtr()->Sety(nu/energy);
      }
      const double v=x->XSec(&state,ps)/units::nb;
      if(!std::isfinite(v))throw std::runtime_error("Nonfinite model probe");
      if(!first_probe)probes << ',';first_probe=false;
      probes << "{\"interaction_index\":" << index << ",\"coordinate\":" << coord
        << ",\"phase_space\":" << quote((ps==kPSTlctl)?"Tl,costheta_l":"W,Q2") << ",\"value_nb_native_density\":" << v << '}';
    }
    ++index;
  }
  std::vector<std::pair<std::string,size_t>> extra;
  for(auto name:{"genie::FermiMover","genie::LocalFGM","genie::RSHelicityAmplModelEMp","genie::RSHelicityAmplModelEMn"})
    extra.emplace_back(name,graph.add(AlgFactory::Instance()->GetAlgorithm(name,"Default")));
  std::ofstream o(output);if(!o)throw std::runtime_error("Cannot open output");o << std::setprecision(17);
  o << "{\"schema_version\":1,\"tune\":" << quote(tune) << ",\"generator_list\":\"EM\",\"target\":" << target
    << ",\"probe\":11,\"energy_GeV\":" << energy << ",\"xml_search_path\":" << quote(utils::xml::GetXMLPathList())
    << ",\"legacy_q2_min\":" << KPhaseSpace::GetQ2MinEM() << ",\"cut_service_source\":"
    << quote(KPhaseSpaceCuts::Instance()->SplineQ2MinCutSourceForProbe(11)) << ",\"overrides\":{";
  first=true;for(auto &kv:overrides){if(!first)o<<',';first=false;o<<quote(kv.first)<<':'<<kv.second;}o<<"},\"nodes\":[";
  for(size_t n=0;n<graph.nodes.size();++n) {
    if(n)o<<',';auto *a=graph.nodes[n];
    o << "{\"id\":" << n << ",\"algorithm\":" << quote(a->Id().Name()) << ",\"config\":" << quote(a->Id().Config()) << ",\"registry\":";
    registry(o,a->GetConfig());o << '}';
  }
  o << "],\"edges\":[";first=true;
  for(auto &e:graph.edges){if(!first)o<<',';first=false;o<<"{\"parent\":"<<e.parent<<",\"child\":"<<e.child<<",\"key\":"<<quote(e.key)<<'}';}
  o << "],\"explicit_dependency_probes\":[";first=true;
  for(auto &e:extra){if(!first)o<<',';first=false;o<<"{\"name\":"<<quote(e.first)<<",\"node\":"<<e.second<<'}';}
  o << "],\"interactions\":[" << interactions.str() << "],\"direct_model_probes\":[" << probes.str() << "],\"resolved_xml\":{";
  first=true;std::set<std::string> files={"master_config.xml","ModelConfiguration.xml","CommonParam.xml","CommonPhaseSpaceCuts.xml","TuneGeneratorList.xml","EventGeneratorListAssembler.xml","FermiMomentumTables.xml"};
  for(auto *a:graph.nodes){auto name=a->Id().Name();files.insert(name.substr(name.rfind(':')+1)+".xml");}
  for(auto &f:files){auto p=utils::xml::GetXMLFilePath(f);if(p.empty())continue;if(!first)o<<',';first=false;o<<quote(f)<<':'<<quote(p);}
  o << "},\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t n=0;n<_dyld_image_count();++n){if(n)o<<',';o<<quote(_dyld_get_image_name(n));}
#endif
  o << "]}\n";o.flush();if(!o)throw std::runtime_error("Output write failed");
  std::cout << "EXPORT COMPLETE: " << index << " interactions, " << graph.nodes.size() << " nodes\n";
  return 0;
} catch(const std::exception &e) {std::cerr << e.what() << '\n';return 2;}
