// Development-only total/placeholder oracle for unchanged H3AMNuGammaPXSec.
#include <fstream>
#include <iostream>
#include <memory>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: anomaly_gamma H3 INPUT OUTPUT [AMNuGamma-Gw=value]");
 if(std::string(argv[1])!="H3"||std::ifstream(argv[3]).good())throw std::runtime_error("Invalid request/output");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("AMNuGamma");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=AlgConfigPool::Instance()->FindRegistry("genie::H3AMNuGammaPXSec","Default");
 for(int i=4;i<argc;++i){std::string s=argv[i];auto pos=s.find('=');if(pos==std::string::npos||s.substr(0,pos)!="AMNuGamma-Gw")throw std::runtime_error("Unsupported override");reg->UnLock();reg->InhibitItemLocks();reg->Set("AMNuGamma-Gw",std::stod(s.substr(pos+1)));reg->RestoreItemLocks();reg->Lock();}
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::H3AMNuGammaPXSec","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("No native H3 model");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);out<<std::setprecision(17);
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"cm2_in_gev_minus2\":"<<units::cm2<<",\"mean_nucleon_mass\":"<<constants::kNucleonMass<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"H3AMNuGammaPXSec.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,hit,probe,assume;double energy;int n=0;
 while(in>>target>>hit>>probe>>energy>>assume){
  std::unique_ptr<Interaction> state(Interaction::AMNuGamma(target,hit,probe,energy));
  if(assume)state->SetBit(kIAssumeFreeNucleon);
  out<<"{\"target\":"<<target<<",\"hit\":"<<hit<<",\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"assume_free\":"<<assume<<",\"total\":"<<xs->Integral(state.get())<<",\"differential_placeholder\":"<<xs->XSec(state.get(),kPSQ2fE)<<"}\n";
  if(++n%1000==0){out.flush();std::cout<<"Native H3 progress "<<n<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Native H3 complete "<<n<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
