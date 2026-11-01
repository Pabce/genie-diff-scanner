// Ordinary PhotonRESPXSec/SF observer with an explicit external table directory.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/HELepton/XSection/PhotonStrucFunc.h"
#include "Physics/HELepton/XSection/Born.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc<5)throw std::runtime_error("usage: photon_res Default|SF INPUT OUTPUT PhotonSFDir=PATH [KEY=VALUE]");
 std::string mode=argv[1];if(mode!="Default"&&mode!="SF")throw std::runtime_error("Unknown observer mode");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 std::string dir;std::map<std::string,double> overrides;
 for(int i=4;i<argc;++i){std::string token=argv[i];auto pos=token.find('=');if(pos==std::string::npos)throw std::runtime_error("Malformed override");auto key=token.substr(0,pos),value=token.substr(pos+1);if(key=="PhotonSFDir"){if(!dir.empty())throw std::runtime_error("Duplicate asset directory");dir=std::filesystem::canonical(value).string();continue;}if(key!="Xsec-Wmin"&&key!="Q2Grid-Min"&&key!="XGrid-Min")throw std::runtime_error("Unsupported override");size_t used=0;double v=std::stod(value,&used);if(used!=value.size()||!std::isfinite(v)||(key=="Xsec-Wmin"?v<0:v<=0)||(key=="XGrid-Min"&&v>1)||overrides.count(key))throw std::runtime_error("Invalid/duplicate numeric override");overrides[key]=v;}
 if(dir.empty())throw std::runtime_error("Explicit asset directory required");
 std::vector<std::string> assets;
 for(int hit:{2212,2112})for(int probe:{12,-12,14,-14,16,-16}){
  std::string path=dir+"/PhotonSF_hitnuc"+std::to_string(hit)+"_hitlep"+std::to_string(probe)+".dat";std::ifstream stream(path);if(!stream)throw std::runtime_error("Missing SF asset");double x,y,previous=0;int n=0;std::string line;while(std::getline(stream,line)){std::istringstream row(line);row>>std::ws;if(row.eof())continue;std::string extra;if(!(row>>x>>y)||(row>>extra)||!std::isfinite(x)||!std::isfinite(y)||x<=previous||x>1)throw std::runtime_error("Invalid SF table row: exactly two finite columns required");previous=x;++n;}if(!stream.eof()||n<5)throw std::runtime_error("Malformed/incomplete SF table");assets.push_back(path);
 }
 if(setenv("PHOTON_SF_DATA_PATH",dir.c_str(),1))throw std::runtime_error("Cannot bind native SF directory");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("GHE19_00b_00_000");run->SetEventGeneratorList("HEDIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=genie::AlgConfigPool::Instance()->FindRegistry("genie::PhotonRESPXSec","Default");if(!reg)throw std::runtime_error("Missing registry");
 for(auto [key,value]:overrides){reg->UnLock();reg->InhibitItemLocks();reg->Set(key,value);reg->RestoreItemLocks();reg->Lock();}
 auto*alg=genie::AlgFactory::Instance()->GetAlgorithm("genie::PhotonRESPXSec","Default");auto*xs=dynamic_cast<const genie::XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Native factory unavailable");
 auto*sf=genie::PhotonStrucFunc::Instance();genie::Born helper;
 std::ifstream input(argv[2]);std::ofstream out(argv[3]);if(!input||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 using namespace genie::constants;
 out<<",\"born_constants\":["<<kGF<<','<<kMw<<','<<kMz<<','<<genie::PDGLibrary::Instance()->Find(-24)->Width()<<','<<genie::PDGLibrary::Instance()->Find(23)->Width()<<"],\"sf_directory\":"<<quote(dir)<<",\"sf_assets\":[";for(size_t i=0;i<assets.size();++i){if(i)out<<',';out<<quote(assets[i]);}out<<"],\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","PhotonRESPXSec.xml","HELeptonXSec.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(genie::utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";size_t count=0;
 if(mode=="SF"){
  int hit,probe;double x;
  while(input>>hit>>probe>>x){if((hit!=2212&&hit!=2112)||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||!std::isfinite(x))throw std::runtime_error("Invalid SF request");double v=sf->EvalSF(hit,probe,x);if(!std::isfinite(v))throw std::runtime_error("Nonfinite native SF");out<<"{\"value\":"<<v<<"}\n";if(++count%1000==0){out.flush();std::cout<<"Photon SF native progress "<<count<<'\n'<<std::flush;}}
 }else{
  int target,hit,probe,final,free;double energy,n1,n2;
  while(input>>target>>hit>>probe>>final>>energy>>n1>>n2>>free){
   const int A=(target/10)%1000,Z=(target/10000)%1000;
   if(target/100000000!=10||A<=0||Z<0||Z>A||!genie::PDGLibrary::Instance()->Find(target)||(hit!=2212&&hit!=2112))throw std::runtime_error("Explicit available ion/physical hit required");
   if((std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||(std::abs(final)!=11&&std::abs(final)!=13&&std::abs(final)!=15&&std::abs(final)!=211)||!genie::PDGLibrary::Instance()->Find(final))throw std::runtime_error("Unrepresented lepton/final tag");
   if(!std::isfinite(energy)||energy<=0||!std::isfinite(n1)||!std::isfinite(n2)||n1< -1||n1>1||n2<0||n2>1||(free!=0&&free!=1))throw std::runtime_error("Malformed chart input");
   const double mass=genie::PDGLibrary::Instance()->Find(hit)->Mass();genie::InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(hit);init.TgtPtr()->SetHitNucP4(TLorentzVector(0,0,0,mass));genie::ProcessInfo proc(genie::kScPhotonResonance,genie::kIntWeakCC);genie::Interaction state(init,proc);state.ExclTagPtr()->SetFinalLepton(final);state.KinePtr()->SetKV(genie::kKVn1,n1);state.KinePtr()->SetKV(genie::kKVn2,n2);if(free)state.SetBit(genie::kIAssumeFreeNucleon);
   double value=xs->XSec(&state,genie::kPSn1n2fE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native density");
   const double ml=state.FSPrimLepton()->Mass(),qmin=alg->GetConfig().GetDouble("Q2Grid-Min"),xmin=qmin/2/energy/mass,x=std::exp(std::log(xmin)-std::log(xmin)*n2),sr=x*helper.GetS(mass,energy),t=helper.GetT(0,ml,sr,n1),structure=sf->EvalSF(hit,probe,x);
   if(!std::isfinite(x)||!std::isfinite(sr)||!std::isfinite(t)||!std::isfinite(structure))throw std::runtime_error("Nonfinite native diagnostic");
   out<<"{\"value\":"<<value<<",\"hit_mass\":"<<mass<<",\"outgoing_mass\":"<<ml<<",\"x\":"<<x<<",\"sr\":"<<sr<<",\"t\":"<<t<<",\"structure\":"<<structure<<",\"Z\":"<<Z<<",\"N\":"<<A-Z<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<"}\n";
   if(++count%100==0){out.flush();std::cout<<"PhotonRES native progress "<<count<<'\n'<<std::flush;}
  }
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"PhotonRES observer complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
