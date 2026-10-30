// Resolve XML with GENIE itself, without instantiating concrete physics models.
// This exports configured possibilities, never an execution/parameter-read trace.
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <map>
#include <vector>
#include "Framework/Algorithm/Algorithm.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Utils/StringUtils.h"
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

class ConfigView : public Algorithm {
public:
  ConfigView(const std::string &name, const std::string &config):Algorithm(name){
    SetId(name,config);
    // Some unused alternatives in a tune reference absent Common* sets. Check
    // those before FindConfig, which otherwise calls exit(78), and retain a
    // structured failure for that configuration rather than losing the pool.
    auto *pool=AlgConfigPool::Instance();
    std::vector<Registry*> local={pool->FindRegistry(name,config)};
    if(config!="Default")local.push_back(pool->FindRegistry(name,"Default"));
    std::map<std::string,std::string> common;
    for(auto *r:local)if(r)for(const auto &kv:r->GetItemMap())
      if(kv.first.find("Common")==0 && r->ItemIsLocal(kv.first)){
        auto value=r->GetString(kv.first);if(!value.empty())common[kv.first.substr(6)]=value;
      }
    for(const auto &entry:common)for(const auto &set:utils::str::Split(entry.second,","))
      if(!pool->CommonList(entry.first,set))throw std::runtime_error("Missing Common"+entry.first+"List/"+set);
    FindConfig();
    // EventGenerator::Configure appends ModelConfiguration at low priority.
    // Reproduce this configuration operation, without invoking LoadConfig.
    if(name=="genie::EventGenerator"){
      auto *global=pool->GlobalParameterList();
      if(!global)throw std::runtime_error("Missing GlobalParameterList");
      AddLowRegistry(global,false);
    }
  }
  const std::vector<Registry*> &layers() const {return fConfVect;}
  void tuneDefault(Registry *r) {if(!r)throw std::runtime_error("Missing TuneGeneratorList");AddTopRegistry(r,false);}
};

int main(int argc, char **argv) try {
  if(argc!=5)throw std::runtime_error("usage: export_genie_catalogue OUTPUT TUNE GENERATOR_LIST XML_NAMES_FILE");
  const std::string output=argv[1],tune=argv[2],list=argv[3];
  if(std::ifstream(output).good())throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName(tune);run->SetEventGeneratorList(list);
  run->EnableBareXSecPreCalc(false);run->BuildTune();
  auto *pool=AlgConfigPool::Instance();
  // Copy: resolving an algorithm can lazily load more Common* registries.
  const auto keys=pool->ConfigKeyList();
  std::map<std::string,std::unique_ptr<ConfigView>> views;
  std::map<std::string,std::string> failures;
  for(const auto &key:keys) {
    if(key.find("::")==std::string::npos)continue;
    auto slash=key.find('/');
    try {views[key]=std::make_unique<ConfigView>(key.substr(0,slash),key.substr(slash+1));}
    catch(const std::exception &e){failures[key]=e.what();}
  }
  auto root=std::make_unique<ConfigView>("genie::EventGeneratorListAssembler",list);
  if(list=="Default")root->tuneDefault(pool->TuneGeneratorList());
  else if(!pool->FindRegistry("genie::EventGeneratorListAssembler",list))throw std::runtime_error("Unknown generator list");
  views["@generator_list"]=std::move(root);
  std::map<const Registry*,std::string> origins;
  std::set<std::string> unique(pool->ConfigKeyList().begin(),pool->ConfigKeyList().end());
  for(const auto &key:unique)origins[pool->FindRegistry(key)]=key;
  std::ofstream o(output);if(!o)throw std::runtime_error("Cannot open output");
  o << std::setprecision(17) << "{\"schema_version\":1,\"tune\":" << quote(tune)
    << ",\"generator_list\":" << quote(list) << ",\"xml_search_path\":" << quote(utils::xml::GetXMLPathList())
    << ",\"scope\":\"configuration_only_no_physics_execution\",\"pool\":{";
  bool first=true;
  for(const auto &key:unique){if(!first)o<<',';first=false;o<<quote(key)<<':';registry(o,*pool->FindRegistry(key));}
  o << "},\"resolved\":{";first=true;
  for(const auto &entry:views){
    if(!first)o<<',';first=false;
    const auto &a=*entry.second;o<<quote(entry.first)<<":{\"layers\":[";
    bool fl=true;
    for(const auto *r:a.layers()) {if(!fl)o<<',';fl=false;o<<quote(origins.at(r));}
    o<<"],\"registry\":";registry(o,a.GetConfig());o<<'}';
  }
  o << "},\"resolution_failures\":{";first=true;
  for(const auto &entry:failures){if(!first)o<<',';first=false;o<<quote(entry.first)<<':'<<quote(entry.second);}
  o << "},\"resolved_xml\":{";first=true;
  std::ifstream names(argv[4]);if(!names)throw std::runtime_error("Missing XML name list");
  std::set<std::string> files;std::string line;
  while(std::getline(names,line))if(!line.empty())files.insert(line);
  for(const auto &key:unique)if(key.find("Common")==0){auto end=key.find("List/");if(end!=std::string::npos)files.insert(key.substr(0,end)+".xml");}
  for(const auto &file:files){auto path=utils::xml::GetXMLFilePath(file);if(!first)o<<',';first=false;o<<quote(file)<<':'<<quote(path);}
  o<<"},\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t i=0;i<_dyld_image_count();++i){if(i)o<<',';o<<quote(_dyld_get_image_name(i));}
#endif
  o<<"]}\n";o.flush();if(!o)throw std::runtime_error("Write failed");
  std::cout<<"CATALOGUE COMPLETE: "<<unique.size()<<" pool registries, "<<views.size()<<" resolved configurations\n";
  return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 2;}
