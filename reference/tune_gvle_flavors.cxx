// Development-only bounded GVLE oracle; never linked by production Python.
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <map>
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
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include <mach-o/dyld.h>
using namespace genie;
struct Graph {
 std::map<const Algorithm*,size_t> ids;std::vector<const Algorithm*> nodes;
 struct Edge{size_t parent,child;std::string key;};std::vector<Edge> edges;
 size_t add(const Algorithm*a){auto old=ids.find(a);if(old!=ids.end())return old->second;
  size_t id=nodes.size();ids[a]=id;nodes.push_back(a);
  for(const auto&kv:a->GetConfig().GetItemMap())if(a->GetConfig().ItemType(kv.first)==kRgAlg){auto child=add(a->SubAlg(kv.first));edges.push_back({id,child,kv.first});}return id;}
};
int main(int argc,char**argv)try {
 if(argc<4)throw std::runtime_error("usage: tune_gvle GVLE INPUT OUTPUT [ibd:KEY=VALUE|nue:KEY=VALUE ...]");
 if(std::string(argv[1]).substr(0,5)!="GVLE:"||std::ifstream(argv[3]).good())throw std::runtime_error("Invalid profile or existing output");
 auto*r=RunOpt::Instance();r->SetTuneName("GVLE18_01a_00_000");r->SetEventGeneratorList("Default");r->EnableBareXSecPreCalc(false);r->BuildTune();
 const std::set<std::string> keys={"CabibboAngle","QEL-FA0","QEL-Ma","QEL-Mv","AnomMagnMoment-P","AnomMagnMoment-N","CKM-Vud"};
 auto*pool=AlgConfigPool::Instance();
 for(int n=4;n<argc;++n){std::string s=argv[n];auto c=s.find(':'),eq=s.find('=');auto who=s.substr(0,c),key=s.substr(c+1,eq-c-1);
  if(c==std::string::npos||eq==std::string::npos||!((who=="ibd"&&keys.count(key))||(who=="nue"&&(key=="WeinbergAngle"||key=="FermiConstant"))))throw std::runtime_error("Bad consumer override");
  auto*reg=pool->FindRegistry(who=="ibd"?"genie::StrumiaVissaniIBDPXSec":"genie::NuElectronPXSec","Default");
  if(!reg)throw std::runtime_error("Missing consumer registry");double v=std::stod(s.substr(eq+1));if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");
  reg->UnLock();reg->InhibitItemLocks();reg->Set(key,v);reg->RestoreItemLocks();reg->Lock();
 }
 int probe=std::stoi(std::string(argv[1]).substr(5)); if(!std::set<int>{12,-12,14,-14,16,-16}.count(probe)) throw std::runtime_error("Unsupported probe");
 InitialState init(1000010010,probe);TLorentzVector beam(0,0,.02,.02);init.SetProbeP4(beam);
 GEVGDriver driver;driver.SetEventGeneratorList("Default");driver.Configure(init);
 auto*list=driver.Interactions();if(!list||list->empty())throw std::runtime_error("Empty native interaction list");
 std::ofstream out(argv[3]);out<<std::setprecision(17);
 out<<"{\"tune\":\"GVLE18_01a_00_000\",\"generator_list\":\"Default\",\"target\":1000010010,\"probe\":"<<probe<<",\"units\":\"GeV^-2 per H1\",\"interactions\":[";
 size_t index=0;for(auto*i:*list){auto*g=driver.FindGenerator(i);if(!g||!g->CrossSectionAlg())throw std::runtime_error("Missing required generator/model");
  if(index++)out<<',';auto*x=g->CrossSectionAlg();out<<"{\"interaction\":"<<quote(i->AsString())<<",\"generator\":"<<quote(g->Id().Name()+"/"+g->Id().Config())<<",\"algorithm\":"<<quote(x->Id().Name()+"/"+x->Id().Config())<<",\"valid_process\":"<<(x->ValidProcess(i)?"true":"false")<<'}';}
 Graph g;std::vector<size_t> roots;for(auto*i:*list)roots.push_back(g.add(driver.FindGenerator(i)->CrossSectionAlg()));
 out<<"],\"graph\":{\"interaction_roots\":[";bool first=true;for(auto id:roots){if(!first)out<<',';first=false;out<<id;}
 out<<"],\"instances\":[";first=true;for(size_t id=0;id<g.nodes.size();++id){if(!first)out<<',';first=false;auto*a=g.nodes[id];out<<"{\"instance\":"<<id<<",\"algorithm\":"<<quote(a->Id().Name()+"/"+a->Id().Config())<<",\"registry\":";registry(out,a->GetConfig());out<<'}';}
 out<<"],\"edges\":[";first=true;for(auto&e:g.edges){if(!first)out<<',';first=false;out<<"{\"parent\":"<<e.parent<<",\"child\":"<<e.child<<",\"key\":"<<quote(e.key)<<'}';}out<<"]},\"consumers\":{";
 first=true;std::set<std::string> seen;for(auto*a:g.nodes){std::string id=a->Id().Name()+"/"+a->Id().Config();if(!seen.insert(id).second)throw std::runtime_error("Distinct bounded instances share an algorithm/config identity: use instance graph");if(!first)out<<',';first=false;out<<quote(id)<<':';registry(out,a->GetConfig());}
 out<<"},\"native_y_epsilon\":"<<controls::kASmallNum<<",\"constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"electron_mass\":"<<constants::kElectronMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"gf\":"<<constants::kGF<<",\"alpha\":"<<constants::kAem<<"},\"pdg_masses\":{";
 first=true;for(int p:{11,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(p))<<':'<<PDGLibrary::Instance()->Find(p)->Mass();}
 out<<"},\"q2_min\":"<<controls::kMinQ2Limit_VLE<<",\"resolved_xml\":{";first=true;
 for(auto name:{"CommonParam.xml","StrumiaVissaniIBDPXSec.xml","IBDXSecMap.xml","QELXSec.xml","NuElectronPXSec.xml","NuElectronXSec.xml","EventGenerator.xml","EventGeneratorListAssembler.xml","ModelConfiguration.xml","master_config.xml"}){auto p=utils::xml::GetXMLFilePath(name);if(p.empty())continue;if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(p);}
 out<<"},\"loaded_images\":[";for(uint32_t n=0;n<_dyld_image_count();++n){if(n)out<<',';out<<quote(_dyld_get_image_name(n));}out<<"]}\n";
 std::ifstream in(argv[2]);double e;size_t rows=0;
 while(in>>e){if(!std::isfinite(e)||e<=0)throw std::runtime_error("Invalid energy");TLorentzVector b(0,0,e,e);double sum=0;out<<"{\"energy\":"<<e<<",\"components\":[";index=0;
  for(auto*i:*list){Interaction state(*i);state.InitStatePtr()->SetProbeP4(b);auto*x=driver.FindGenerator(i)->CrossSectionAlg();double v=x->Integral(&state);if(!std::isfinite(v))throw std::runtime_error("Nonfinite component");if(index++)out<<',';out<<v;sum+=std::max(v,0.);}
  double total=driver.XSecSum(b);if(!std::isfinite(total))throw std::runtime_error("Nonfinite driver sum");out<<"],\"sum_clamped\":"<<sum<<",\"driver_total\":"<<total<<"}\n";out.flush();std::cout<<"GVLE native energy "<<e<<" complete\n"<<std::flush;++rows;
 }if(!in.eof()||!out)throw std::runtime_error("Incomplete I/O");std::cout<<"GVLE complete "<<rows<<" energies\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
