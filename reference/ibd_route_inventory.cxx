// Local source-reference observer for exact IBD map keys and delegates.
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/Target.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/InverseBetaDecay/XSection/IBDXSecMap.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

using namespace genie;

class InspectableMap : public IBDXSecMap {
public:
  using IBDXSecMap::SelectModel;
};

static RgAlg algorithm_id(const std::string& name) {
  const auto p=name.rfind('/');
  if(p==std::string::npos) throw std::runtime_error("Missing algorithm/configuration separator");
  return RgAlg(name.substr(0,p),name.substr(p+1));
}

int main(int argc,char** argv) try {
  if(argc!=6) throw std::runtime_error("usage: ibd_route_inventory TUNE MODE REFINEMENTS TARGETS OUTPUT");
  const std::string mode=argv[2];
  if(mode!="as-configured" && mode!="pdg" && mode!="isotope" && mode!="klv-default" && mode!="reconfigure")
    throw std::runtime_error("Unknown IBD map mode");
  if(std::ifstream(argv[5]).good()) throw std::runtime_error("Output exists");
  auto* run=RunOpt::Instance();
  run->SetTuneName(argv[1]);
  run->SetEventGeneratorList("IBD");
  run->EnableBareXSecPreCalc(false);
  run->BuildTune();
  auto* cfg=AlgConfigPool::Instance()->FindRegistry("genie::IBDXSecMap","Default");
  if(!cfg) throw std::runtime_error("Missing IBD map");
  std::ifstream refs(argv[3]);
  std::vector<std::string> added;
  if(mode!="as-configured") {
    cfg->UnLock(); cfg->InhibitItemLocks();
    cfg->Set("IsotopesUseSameModel",mode=="isotope");
    if(mode=="klv-default") cfg->Set("IBDNucXSecModel",algorithm_id("genie::KLVOxygenIBDPXSec/Default"));
    int pdg; std::string model;
    while(refs>>pdg>>model) {
      const std::string key="IBDNucXSecModel@Pdg="+std::to_string(pdg);
      cfg->Set(key,algorithm_id(model));
      added.push_back(key);
    }
    if(!refs.eof()) throw std::runtime_error("Bad refinement input");
    cfg->RestoreItemLocks(); cfg->Lock();
  }
  InspectableMap inspected;
  inspected.Configure("Default");
  if(mode=="reconfigure") {
    // Observe repeated LoadConfig on the same object versus a fresh one.
    cfg->UnLock(); cfg->InhibitItemLocks();
    for(const auto& k : added) cfg->DeleteEntry(k);
    cfg->RestoreItemLocks(); cfg->Lock();
    inspected.Configure(*cfg);
  }
  const auto* factory=dynamic_cast<const IBDXSecMap*>(
    AlgFactory::Instance()->GetAlgorithm("genie::IBDXSecMap","Default"));
  if(!factory) throw std::runtime_error("Missing actual factory IBDXSecMap");
  std::ifstream in(argv[4]);
  std::ofstream out(argv[5]);
  if(!in || !out) throw std::runtime_error("Open failed");
  out<<std::setprecision(17);
  out<<"{\"tune\":"<<quote(argv[1])<<",\"mode\":"<<quote(mode)<<",\"factory_registry\":";
  registry(out,factory->GetConfig());
  out<<",\"inspected_registry\":"; registry(out,inspected.GetConfig());
  out<<",\"resolved_xml\":{";
  bool first=true;
  for(const auto* f : {"IBDXSecMap.xml","StrumiaVissaniIBDPXSec.xml","KLVOxygenIBDPXSec.xml",
                        "QELXSec.xml","master_config.xml","ModelConfiguration.xml","CommonParam.xml"}) {
    if(!first) out<<',';
    first=false; out<<quote(f)<<':'<<quote(utils::xml::GetXMLFilePath(f));
  }
  out<<"},\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t i=0;i<_dyld_image_count();++i) {if(i) out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
  out<<"]}\n";

  int target,probe,hit,values;
  double e,q2;
  size_t n=0;
  while(in>>target>>probe>>hit>>e>>q2>>values) {
    std::unique_ptr<Interaction> state(Interaction::IBD(target,hit,probe,e));
    state->KinePtr()->SetQ2(q2);
    const auto& t=state->InitState().Tgt();
    const auto* child=inspected.SelectModel(t);
    if(!child) throw std::runtime_error("Unresolved child");
    const bool valid=inspected.ValidProcess(state.get());
    const bool fvalid=factory->ValidProcess(state.get());
    const bool kinematic=valid && inspected.ValidKinematics(state.get());
    out<<"{\"target\":"<<target<<",\"target_resolved\":"<<t.Pdg()<<",\"A\":"<<t.A()<<",\"Z\":"<<t.Z()
       <<",\"catalog_present\":"<<(PDGLibrary::Instance()->Find(target) ? "true" : "false")
       <<",\"probe\":"<<probe<<",\"hit\":"<<hit<<",\"energy\":"<<e<<",\"Q2\":"<<q2
       <<",\"selected\":"<<quote(child->Id().Name()+"/"+child->Id().Config())
       <<",\"valid_process\":"<<(valid?"true":"false")<<",\"factory_valid_process\":"<<(fvalid?"true":"false")
       <<",\"valid_kinematics\":"<<(kinematic?"true":"false");
    if(values) {
      out<<",\"map_density\":"<<inspected.XSec(state.get(),kPSQ2fE)
         <<",\"map_total\":"<<inspected.Integral(state.get())
         <<",\"factory_density\":"<<factory->XSec(state.get(),kPSQ2fE)
         <<",\"factory_total\":"<<factory->Integral(state.get())
         <<",\"direct_density\":"<<child->XSec(state.get(),kPSQ2fE)
         <<",\"direct_total\":"<<child->Integral(state.get());
    }
    out<<"}\n";
    if(++n%250==0) {out.flush();std::cout<<"IBD route rows "<<n<<std::endl;}
  }
  if(!in.eof() || !out) throw std::runtime_error("Bad input/output");
  std::cout<<"IBD route rows complete "<<n<<std::endl;
  return 0;
} catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 2;}
