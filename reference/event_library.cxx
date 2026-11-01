// Actual optional EvtLibPXSec::Integral observer. Differential XSec is never called.
#include <cmath>
#include <fstream>
#include <sstream>
#include <map>
#include <TSystem.h>
#include <TFile.h>
#include <TGraph.h>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Conventions/Units.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc!=6||std::string(argv[1])!="EvtLib"||std::ifstream(argv[3]).good())throw std::runtime_error("event_library EvtLib INPUT NEW_OUTPUT NativeLibrary=PATH EventLibraryPath=PATH");
 std::map<std::string,std::string>args;for(int i=4;i<6;++i){std::string token=argv[i];auto eq=token.find('=');if(eq==std::string::npos||!args.emplace(token.substr(0,eq),token.substr(eq+1)).second)throw std::runtime_error("Malformed/duplicate argument");}
 if(!args.count("NativeLibrary")||!args.count("EventLibraryPath"))throw std::runtime_error("Explicit library/asset paths required");
 if(gSystem->Load(args.at("NativeLibrary").c_str())<0)throw std::runtime_error("Optional library unavailable");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 TFile asset(args.at("EventLibraryPath").c_str(),"READ");if(asset.IsZombie())throw std::runtime_error("Missing event-library asset");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("EX00_00a_00_000");run->SetEventGeneratorList("Default");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=genie::AlgConfigPool::Instance()->FindRegistry("genie::evtlib::EvtLibPXSec","Default");if(!reg)throw std::runtime_error("Registry missing");reg->UnLock();reg->InhibitItemLocks();reg->Set("EventLibraryPath",args.at("EventLibraryPath"));reg->RestoreItemLocks();reg->Lock();
 auto*alg=genie::AlgFactory::Instance()->GetAlgorithm("genie::evtlib::EvtLibPXSec","Default");auto*xs=dynamic_cast<const genie::XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Optional factory unavailable");auto*pdg=genie::PDGLibrary::Instance();
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17)<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"graph_unit\":"<<1e-38*genie::units::cm2<<",\"resolved_xml\":{";bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","EvtLibPXSec.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(genie::utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";std::string request;size_t count=0;
 while(std::getline(in,request)){
  std::istringstream row(request);int target,probe;double e;std::string current,extra;if(!(row>>target>>probe>>current>>e)||(row>>extra))throw std::runtime_error("Exactly four request fields required");
  if(!std::isfinite(e)||e<0||!pdg->Find(target,false)||!pdg->Find(probe,false)||(current!="CC"&&current!="NC"&&current!="EM"))throw std::runtime_error("Invalid request");
  genie::InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,e,e));genie::ProcessInfo proc(genie::kScQuasiElastic,current=="CC"?genie::kIntWeakCC:current=="NC"?genie::kIntWeakNC:genie::kIntEM);genie::Interaction state(init,proc);
  int canonical=current=="NC"?(probe>0?14:-14):probe;std::string probe_name=current=="NC"?(probe>0?"nu":"nu_bar"):pdg->Find(probe)->GetName();std::string path=std::string(pdg->Find(target)->GetName())+"/"+(current=="CC"?"cc":"nc")+"/"+probe_name+"/xsec";
  auto*g=current=="EM"?nullptr:dynamic_cast<TGraph*>(asset.Get(path.c_str()));double value=xs->Integral(&state);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native total");
  out<<"{\"value\":"<<value<<",\"native_graph_present\":"<<(g?"true":"false")<<",\"graph_path\":"<<quote(path)<<",\"canonical_probe\":"<<canonical<<",\"graph_points\":"<<(g?g->GetN():-1)<<",\"sorted_x\":"<<(g&&g->TestBit(TGraph::kIsSortedX)?"true":"false")<<",\"direct_graph_value\":";if(g)out<<g->Eval(e);else out<<"null";out<<"}\n";
  if(++count%40==0){out.flush();std::cout<<"EvtLib native totals "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"EvtLib complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
