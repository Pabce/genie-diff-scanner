// Development-only concrete factory/list audit. No XSec/Integral/event sampling.
// Each case is a fresh fork from a configured but factory-empty native parent.
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
#include <TLorentzVector.h>
#include <TClass.h>
#include <TROOT.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/EventGeneratorListAssembler.h"
#include "Framework/EventGen/EventGeneratorList.h"
#include "Framework/EventGen/EventGeneratorI.h"
#include "Framework/EventGen/InteractionListGeneratorI.h"
#include "Framework/EventGen/InteractionList.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/InitialState.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
void atomic(const fs::path&p,const std::string&s){std::ofstream f(p.string()+".tmp");f<<s<<'\n';f.close();fs::rename(p.string()+".tmp",p);}
std::vector<std::string> images(){std::vector<std::string> r;
#ifdef __APPLE__
for(uint32_t i=0;i<_dyld_image_count();i++)r.push_back(_dyld_get_image_name(i));
#endif
return r;}
void strings(std::ostream&o,const std::vector<std::string>&v){o<<'[';bool first=true;for(auto&s:v){if(!first)o<<',';first=false;o<<quote(s);}o<<']';}
void algorithm(std::ostream&o,const Algorithm*a){o<<"{\"name\":"<<quote(a->Id().Name())<<",\"config\":"<<quote(a->Id().Config())<<",\"registry\":";registry(o,a->GetConfig());o<<'}';}
class InclusiveConfigurationView:public Algorithm {
public:
 explicit InclusiveConfigurationView(const std::string&config):Algorithm("genie::EventGenerator"){
  SetId("genie::EventGenerator",config);FindConfig();
  auto*global=AlgConfigPool::Instance()->GlobalParameterList();
  if(!global)throw std::runtime_error("Missing GlobalParameterList");
  AddLowRegistry(global,false);
 }
};
struct Case{std::string id,kind,name,config;};
int child(const Case&c,const fs::path&dir,const std::string&tune,const std::vector<std::string>&parent_images){
 auto stage=[&](const std::string&s){atomic(dir/(c.id+".stage.json"),"{\"stage\":"+quote(s)+"}");};
 try {
 stage("factory "+c.name+"/"+c.config);
 std::ofstream out(dir/(c.id+".native.json.partial"));out<<std::setprecision(17);
 out<<"{\"case_id\":"<<quote(c.id)<<",\"tune\":"<<quote(tune)<<",\"kind\":"<<quote(c.kind)<<",\"requested_algorithm\":"<<quote(c.name)<<",\"requested_config\":"<<quote(c.config);
 auto*klass=gROOT->GetClass(c.name.c_str());
 if(!klass){out<<",\"outcome\":\"missing_dictionary\"}";out.close();fs::rename(dir/(c.id+".native.json.partial"),dir/(c.id+".native.json"));return 0;}
 if(c.kind=="list")RunOpt::Instance()->SetEventGeneratorList(c.config);
 std::unique_ptr<InclusiveConfigurationView> view;
 const Algorithm*a=nullptr;
 if(c.kind=="route"){view=std::make_unique<InclusiveConfigurationView>(c.config);a=view.get();}
 else a=AlgFactory::Instance()->GetAlgorithm(c.name,c.config);
 if(!a)throw std::runtime_error("Null native factory result");
 out<<",\"algorithm\":";algorithm(out,a);
 if(c.kind=="route"){
  // Exact EventGenerator::Configure registry precedence and exact ILstGen
  // SubAlg consumer, without invoking event-record/transport modules. The
  // separate full-list audit records whether the actual driver can construct.
  stage("inclusive interaction generator "+c.config);
  auto*ig=dynamic_cast<const InteractionListGeneratorI*>(a->SubAlg("ILstGen"));
  if(!ig)throw std::runtime_error("Native ILstGen has wrong interface");
  out<<",\"routing_mode\":\"native_enumerator_event_modules_not_executed\",\"interaction_generator\":";algorithm(out,ig);
  const auto&reg=a->GetConfig();const std::string xkey="XSecModel@genie::EventGenerator/"+c.config;
  out<<",\"selected_xsec_key\":"<<quote(xkey)<<",\"selected_xsec\":";
  if(reg.Exists(xkey)){auto x=reg.GetAlg(xkey);out<<"{\"name\":"<<quote(x.name)<<",\"config\":"<<quote(x.config)<<'}';}else out<<"null";
  out<<",\"routes\":[";bool first=true;
  const int targets[]={11,2212,2112,1000010010,1000010020,1000020030,1000020040,1000030070,1000060120,1000070140,1000080160,1000130270,1000180400,1000200400,1000260560,1000822080};
  const int probes[]={-16,-14,-12,-15,-13,-11,11,12,13,14,15,16,2000010000,-2000010000};
  for(int t:targets)for(int p:probes){
   stage("inclusive enumerate "+c.config+" target="+std::to_string(t)+" probe="+std::to_string(p));
   if(!first)out<<',';first=false;out<<"{\"target\":"<<t<<",\"probe\":"<<p;
   auto*target=PDGLibrary::Instance()->Find(t);auto*probe=PDGLibrary::Instance()->Find(p);
   if(!target||!probe){out<<",\"outcome\":\"missing_PDG_entry\"}";continue;}
   double energy=std::max(10.,probe->Mass()+1.);InitialState init(t,p);init.SetProbeP4(TLorentzVector(0,0,std::sqrt(energy*energy-probe->Mass()*probe->Mass()),energy));
   std::unique_ptr<InteractionList> rows(ig->CreateInteractionList(init));
   out<<",\"energy_GeV\":"<<energy<<",\"interactions\":[";bool fi=true;
   if(rows)for(auto*i:*rows){if(!fi)out<<',';fi=false;out<<"{\"id\":"<<quote(i->AsString())<<",\"hit_pdg\":"<<i->InitState().Tgt().HitNucPdg()<<",\"scattering\":"<<int(i->ProcInfo().ScatteringTypeId())<<",\"current\":"<<int(i->ProcInfo().InteractionTypeId())<<'}';}
   out<<"],\"outcome\":"<<quote(rows?"enumerated":"native_null_list")<<'}';
  }
  out<<']';
 }
 if(c.kind=="list"){
  stage("AssembleGeneratorList "+c.config);
  auto*assembler=dynamic_cast<const EventGeneratorListAssembler*>(a);if(!assembler)throw std::runtime_error("Not a native list assembler");
  std::unique_ptr<EventGeneratorList> list(const_cast<EventGeneratorListAssembler*>(assembler)->AssembleGeneratorList());
  out<<",\"generators\":[";bool fg=true;
  for(auto*g:*list){if(!fg)out<<',';fg=false;out<<"{\"event_generator\":";algorithm(out,g);out<<",\"interaction_generator\":";algorithm(out,g->IntListGenerator());out<<",\"cross_section\":";algorithm(out,g->CrossSectionAlg());out<<'}';}
  out<<"],\"routes\":[";bool fr=true;
  // Source-branch inventory representatives. Family qualification separately
  // expands actual applicable masses, target branches and energy domains.
  const int targets[]={11,2212,2112,1000010010,1000010020,1000020030,1000020040,1000030070,1000060120,1000070140,1000080160,1000130270,1000180400,1000200400,1000260560,1000822080};
  const int probes[]={-16,-14,-12,-15,-13,-11,11,12,13,14,15,16,2000010000,-2000010000};
  for(auto*g:*list){auto*ig=g->IntListGenerator();auto*x=g->CrossSectionAlg();
   for(int t:targets)for(int p:probes){
    stage("enumerate "+g->Id().Key()+" target="+std::to_string(t)+" probe="+std::to_string(p));
    auto*target=PDGLibrary::Instance()->Find(t);auto*probe=PDGLibrary::Instance()->Find(p);
    if(!fr)out<<',';fr=false;out<<"{\"generator\":"<<quote(g->Id().Key())<<",\"target\":"<<t<<",\"probe\":"<<p;
    if(!target||!probe){out<<",\"outcome\":\"missing_PDG_entry\"}";continue;}
    double energy=std::max(10.,probe->Mass()+1.);InitialState init(t,p);init.SetProbeP4(TLorentzVector(0,0,std::sqrt(energy*energy-probe->Mass()*probe->Mass()),energy));
    std::unique_ptr<InteractionList> rows(ig->CreateInteractionList(init));
    out<<",\"energy_GeV\":"<<energy<<",\"interactions\":[";bool fi=true;
    if(rows)for(auto*i:*rows){if(!fi)out<<',';fi=false;out<<"{\"id\":"<<quote(i->AsString())<<",\"hit_pdg\":"<<i->InitState().Tgt().HitNucPdg()<<",\"scattering\":"<<int(i->ProcInfo().ScatteringTypeId())<<",\"current\":"<<int(i->ProcInfo().InteractionTypeId())<<",\"xsec\":"<<quote(x->Id().Key())<<'}';}
    out<<"],\"outcome\":"<<quote(rows?"enumerated":"native_null_list")<<'}';out.flush();
   }
  }
  out<<']';
 }
 stage("completed");out<<",\"outcome\":\"constructed\",\"new_loaded_images\":[";bool first=true;
 std::set<std::string> before(parent_images.begin(),parent_images.end());for(auto&i:images())if(!before.count(i)){if(!first)out<<',';first=false;out<<quote(i);}out<<"]}";out.close();
 fs::rename(dir/(c.id+".native.json.partial"),dir/(c.id+".native.json"));return 0;
 }catch(const std::exception&e){std::cerr<<"CASE ERROR: "<<e.what()<<'\n';return 2;}
}
int main(int argc,char**argv)try{
 if(argc!=7)throw std::runtime_error("usage: runtime_inventory TUNE CASES OUT UNIT_SECONDS CASE_SECONDS XMLNAMES");
 std::string tune=argv[1];fs::path dir=argv[3];fs::create_directories(dir);double budget=std::stod(argv[4]),casecap=std::stod(argv[5]);
 auto start=Clock::now();auto*run=RunOpt::Instance();run->SetTuneName(tune);run->SetEventGeneratorList("Default");run->EnableBareXSecPreCalc(false);run->BuildTune();
 AlgConfigPool::Instance();PDGLibrary::Instance();auto parent_images=images();
 std::ostringstream context;context<<"{\"tune\":"<<quote(tune)<<",\"loaded_images\":";strings(context,parent_images);context<<",\"resolved_xml\":{";
 std::ifstream xml(argv[6]);std::string line;bool first=true;while(std::getline(xml,line)){auto path=utils::xml::GetXMLFilePath(line);if(path.empty())continue;if(!first)context<<',';first=false;context<<quote(line)<<':'<<quote(path);}context<<"}}";
 auto contextpath=dir/"context.json";if(!fs::exists(contextpath))atomic(contextpath,context.str());
 // Close all request streams before fork. Native error exits can seek shared
 // inherited descriptors; a complete in-memory request vector isolates parent.
 xml.close();std::vector<Case> requests;
 {std::ifstream input(argv[2]);Case row;while(input>>row.id>>row.kind>>row.name>>row.config){
   if(row.id.size()!=20 || row.id.find_first_not_of("0123456789abcdef")!=std::string::npos ||
      (row.kind!="factory" && row.kind!="list" && row.kind!="route") || row.name.rfind("genie::",0)!=0)
     throw std::runtime_error("Malformed frozen request row");
   requests.push_back(row);
  }if(!input.eof())throw std::runtime_error("Incomplete frozen request row");}
 int done=0;for(const auto&c:requests){
  auto receipt=dir/(c.id+".receipt.json");if(fs::exists(receipt))continue;
  if(std::chrono::duration<double>(Clock::now()-start).count()+casecap+2>budget)break;
  auto log=dir/(c.id+".log");if(fs::exists(log))throw std::runtime_error("Unreceipted case preserved; reconcile before resuming "+c.id);
  auto cstart=Clock::now();std::cout<<"Native inventory "<<tune<<' '<<c.kind<<' '<<c.name<<'/'<<c.config<<std::endl;
  std::cout.flush();std::cerr.flush();pid_t pid=fork();if(pid<0)throw std::runtime_error("fork failed");
  if(pid==0){freopen(log.c_str(),"w",stdout);freopen(log.c_str(),"a",stderr);int rc=child(c,dir,tune,parent_images);std::cout.flush();std::cerr.flush();_exit(rc);}
  int status=0;bool timeout=false;double last=0;
  while(waitpid(pid,&status,WNOHANG)==0){double elapsed=std::chrono::duration<double>(Clock::now()-cstart).count();if(elapsed>=casecap){kill(pid,SIGKILL);waitpid(pid,&status,0);timeout=true;break;}if(elapsed-last>=10){std::cout<<"Still constructing "<<c.name<<'/'<<c.config<<" elapsed="<<elapsed<<std::endl;last=elapsed;}std::this_thread::sleep_for(std::chrono::milliseconds(10));}
  double elapsed=std::chrono::duration<double>(Clock::now()-cstart).count();int code=WIFEXITED(status)?WEXITSTATUS(status):-WTERMSIG(status);
  std::ostringstream r;r<<std::setprecision(17)<<"{\"id\":"<<quote(c.id)<<",\"kind\":"<<quote(c.kind)<<",\"algorithm\":"<<quote(c.name)<<",\"configuration\":"<<quote(c.config)<<",\"exit_code\":"<<code<<",\"timeout\":"<<(timeout?"true":"false")<<",\"seconds\":"<<elapsed<<",\"native_complete\":"<<((code==0&&fs::exists(dir/(c.id+".native.json")))?"true":"false")<<'}';atomic(receipt,r.str());done++;
 }
 std::cout<<"UNIT COMPLETE "<<tune<<" new_cases="<<done<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
