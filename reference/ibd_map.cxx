// Native protected dispatch inspection through a C++ derived access shim.
// No source modification, private access, or implementation replacement.
#include <fstream>
#include <iostream>
#include <memory>
#include "catalogue_json.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Interaction/Interaction.h"
#include "Physics/InverseBetaDecay/XSection/IBDXSecMap.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
class InspectableMap:public IBDXSecMap { public:using IBDXSecMap::SelectModel; };
int main(int argc,char**argv)try{
 if(argc!=4)throw std::runtime_error("usage: ibd_map default|pdg|isotope INPUT OUTPUT");
 const std::string mode=argv[1];if(mode!="default"&&mode!="pdg"&&mode!="isotope")throw std::runtime_error("Bad profile");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("IBD");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=AlgConfigPool::Instance()->FindRegistry("genie::IBDXSecMap","Default");
 if(mode!="default"){
  reg->UnLock();reg->InhibitItemLocks();reg->Set("IsotopesUseSameModel",mode=="isotope");
  reg->Set("IBDNucXSecModel@Pdg=1000080160",RgAlg("genie::KLVOxygenIBDPXSec","Default"));
  reg->RestoreItemLocks();reg->Lock();
 }
 InspectableMap model;model.Configure("Default");std::ifstream in(argv[2]);std::ofstream out(argv[3]);out<<std::setprecision(17);
 out<<"{\"mode\":"<<quote(mode)<<",\"registry\":";registry(out,model.GetConfig());out<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","IBDXSecMap.xml","StrumiaVissaniIBDPXSec.xml","KLVOxygenIBDPXSec.xml","QELXSec.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,hit,probe;double energy;size_t n=0;
 while(in>>target>>hit>>probe>>energy){
  std::unique_ptr<Interaction> state(Interaction::IBD(target,hit,probe,energy));state->KinePtr()->SetQ2(1e-8);
  const auto*selected=model.SelectModel(state->InitState().Tgt());
  out<<"{\"target\":"<<target<<",\"hit\":"<<hit<<",\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"selected\":"<<quote(selected->Id().Name())<<",\"config\":"<<quote(selected->Id().Config())<<",\"valid_process\":"<<(model.ValidProcess(state.get())?"true":"false")<<",\"total\":"<<model.Integral(state.get())<<"}\n";++n;
 }
 if(!in.eof()||!out)throw std::runtime_error("Bad input/output");std::cout<<"Native IBD map complete "<<n<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
