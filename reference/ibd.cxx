// Development-only IBD oracle. All reference values come from unchanged GENIE.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv) try {
 if(argc<4)throw std::runtime_error("usage: ibd MODEL INPUT OUTPUT [KEY=VALUE ...]");
 const std::string model=argv[1];
 if(model!="StrumiaVissaniIBDPXSec"&&model!="KLVOxygenIBDPXSec"&&model!="IBDXSecMap")throw std::runtime_error("Unsupported model");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*r=RunOpt::Instance();r->SetTuneName("G21_11a_00_000");r->SetEventGeneratorList("IBD");r->EnableBareXSecPreCalc(false);r->BuildTune();
 auto*pool=AlgConfigPool::Instance();auto*tunable=pool->CommonList("Param","Tunable");
 const std::set<std::string> allowed={"CabibboAngle","QEL-FA0","QEL-Ma","QEL-Mv","AnomMagnMoment-P","AnomMagnMoment-N","FermiConstant","FineStructureConstant"};
 tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=4;i<argc;++i){const std::string s=argv[i];const auto eq=s.find('=');const auto key=s.substr(0,eq);if(eq==std::string::npos||!allowed.count(key))throw std::runtime_error("Unsupported override");tunable->Set(key,std::stod(s.substr(eq+1)));}
 tunable->RestoreItemLocks();tunable->Lock();
 const auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::"+model,"Default");
 const auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Native model unavailable");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("Input/output unavailable");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());
 out<<",\"constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"electron_mass\":"<<constants::kElectronMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"gf\":"<<constants::kGF<<",\"alpha\":"<<constants::kAem<<"},\"pdg_masses\":{";
 bool first=true;for(int pdg:{11,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"q2_min\":"<<controls::kMinQ2Limit_VLE<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"resolved_xml\":{";
 first=true;for(auto name:{"CommonParam.xml","StrumiaVissaniIBDPXSec.xml","KLVOxygenIBDPXSec.xml","IBDXSecMap.xml","QELXSec.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int target,hit,probe,total;double energy,q2;size_t n=0;
 while(in>>target>>hit>>probe>>energy>>q2>>total){
  if(!std::isfinite(energy)||energy<=0||!std::isfinite(q2))throw std::runtime_error("Malformed numeric input");
  std::unique_ptr<Interaction> state(Interaction::IBD(target,hit,probe,energy));state->KinePtr()->SetQ2(q2);
  const bool vp=xs->ValidProcess(state.get()),vk=xs->ValidKinematics(state.get());
  const auto bounds=state->PhaseSpace().Limits(kKVQ2);const double value=total?xs->Integral(state.get()):xs->XSec(state.get(),kPSQ2fE);
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite native value");
  out<<"{\"target\":"<<target<<",\"hit\":"<<hit<<",\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"q2\":"<<q2<<",\"total\":"<<total<<",\"value\":"<<value<<",\"valid_process\":"<<(vp?"true":"false")<<",\"valid_kinematics\":"<<(vk?"true":"false")<<",\"threshold\":"<<state->PhaseSpace().Threshold()<<",\"q2_bounds\":["<<bounds.min<<','<<bounds.max<<"]}\n";
  if(++n%1000==0){out.flush();std::cout<<"IBD native progress "<<n<<" points\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"IBD native complete "<<n<<" points\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
