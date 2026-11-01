// Independent linked-native Bardin IMD diagnostics; no GENIE source edits.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/NuElectron/XSection/BardinIMDRadCorPXSec.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
struct Li2Access {using type=double (BardinIMDRadCorPXSec::*)(double) const;friend type private_method(Li2Access);};
template<typename Tag,typename Tag::type Method> struct PrivateMethod {friend typename Tag::type private_method(Tag){return Method;}};
template struct PrivateMethod<Li2Access,&BardinIMDRadCorPXSec::Li2>;
int main(int argc,char**argv)try{
 if(argc!=4)throw std::runtime_error("usage: bardin AUX|DENSITY INPUT OUTPUT");
 const std::string mode=argv[1];if(mode!="AUX"&&mode!="DENSITY")throw std::runtime_error("Unknown mode");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("IMD");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::BardinIMDRadCorPXSec","Default");auto*xs=dynamic_cast<const BardinIMDRadCorPXSec*>(alg);if(!xs)throw std::runtime_error("Missing Bardin algorithm");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"constants\":{\"electron_mass\":"<<constants::kElectronMass<<",\"muon_mass\":"<<constants::kMuonMass<<",\"fermi_constant\":"<<constants::kGF<<",\"alpha\":"<<constants::kAem<<"},\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","BardinIMDRadCorPXSec.xml","IMDXSec.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"adapter_profile\":\"ordinary_IMD_factory; private_Li2_observer_or_direct_native_y_density\"}\n";
 size_t count=0;
 if(mode=="AUX"){
  double z;while(in>>z){double value=(xs->*private_method(Li2Access{}))(z);if(!std::isfinite(value))throw std::runtime_error("Nonfinite Li2");out<<"{\"z\":"<<z<<",\"value\":"<<value<<"}\n";++count;}
 }else{
  int target,assume,total;double energy,y;
  while(in>>target>>energy>>y>>assume>>total){
   std::unique_ptr<Interaction> state(Interaction::IMD(target,energy));state->KinePtr()->Sety(y);if(assume)state->SetBit(kIAssumeFreeElectron);
   double value=xs->XSec(state.get(),kPSyfE),integral=total?xs->Integral(state.get()):0.;auto bounds=state->PhaseSpace().Limits(kKVy);
   if(!std::isfinite(value)||!std::isfinite(integral))throw std::runtime_error("Nonfinite Bardin density/total");
   out<<"{\"value\":"<<value<<",\"native_total\":"<<integral<<",\"target_Z\":"<<state->InitState().Tgt().Z()<<",\"threshold\":"<<state->PhaseSpace().Threshold()<<",\"native_y_bounds\":["<<bounds.min<<','<<bounds.max<<"],\"final_mass\":"<<state->FSPrimLepton()->Mass()<<"}\n";
   if(++count%100==0){out.flush();std::cout<<"Bardin progress "<<count<<'\n'<<std::flush;}
  }
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Bardin complete "<<count<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
