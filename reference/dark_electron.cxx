// Isolated optional native DMElectron observer. No installed source/XML changes.
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <TSystem.h>
#include <TDatabasePDG.h>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("dark_electron Velocity0|Velocity2 INPUT NEW_OUTPUT NativeLibrary=PATH DarkMass=VALUE MediatorMass=VALUE [XMLKEY=VALUE]");
 std::string config=argv[1];if(config!="Velocity0"&&config!="Velocity2")throw std::runtime_error("Explicit native velocity config required");
 std::map<std::string,std::string> args;
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');if(eq==std::string::npos||!args.emplace(s.substr(0,eq),s.substr(eq+1)).second)throw std::runtime_error("Malformed/duplicate argument");}
 if(!args.count("NativeLibrary")||!args.count("DarkMass")||!args.count("MediatorMass"))throw std::runtime_error("Explicit optional library and PDG masses required");
 if(gSystem->Load(args.at("NativeLibrary").c_str())<0)throw std::runtime_error("Optional native library unavailable");
 double dm=std::stod(args.at("DarkMass")),med=std::stod(args.at("MediatorMass"));
 if(!std::isfinite(dm)||dm<=0||!std::isfinite(med)||med<=0)throw std::runtime_error("Invalid PDG masses");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("GDM18_00a_00_000");run->SetEventGeneratorList("Default");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pdg=genie::PDGLibrary::Instance();pdg->AddDarkMatter(dm,med/dm);
 // The application helper creates only the particle. Explicitly record the
 // standard ROOT antiparticle extension for the source-supported anti-DM branch.
 if(!pdg->Find(genie::kPdgAntiDarkMatter,false))pdg->DBase()->AddAntiParticle("chi_dm_bar",genie::kPdgAntiDarkMatter);
 if(!pdg->Find(genie::kPdgAntiDarkMatter,false))throw std::runtime_error("Antiparticle PDG extension failed");
 auto*reg=genie::AlgConfigPool::Instance()->FindRegistry("genie::DMElectronPXSec",config);if(!reg)throw std::runtime_error("Native registry missing");
 const std::set<std::string> keys={"ZpCoupling","DarkLeftCharge","DarkRightCharge","DarkScalarCharge","ElectronLeftCharge","ElectronRightCharge"};
 for(const auto&item:args){if(item.first=="NativeLibrary"||item.first=="DarkMass"||item.first=="MediatorMass")continue;if(!keys.count(item.first))throw std::runtime_error("Unsupported override");double v=std::stod(item.second);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");reg->UnLock();reg->InhibitItemLocks();reg->Set(item.first,v);reg->RestoreItemLocks();reg->Lock();}
 auto*alg=genie::AlgFactory::Instance()->GetAlgorithm("genie::DMElectronPXSec",config);auto*xs=dynamic_cast<const genie::XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Native optional factory unavailable");
 std::ifstream input(argv[2]);std::ofstream out(argv[3]);if(!input||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"configuration\":"<<quote(config)<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"dark_mass\":"<<pdg->Find(genie::kPdgDarkMatter)->Mass()<<",\"mediator_mass\":"<<pdg->Find(genie::kPdgMediator)->Mass()<<",\"electron_mass\":"<<genie::constants::kElectronMass<<",\"epsilon\":"<<genie::controls::kASmallNum<<",\"antiparticle_pdg_extension\":true,\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","DMElectronPXSec.xml","DMElectronXSec.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(genie::utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,probe,free,mode;double energy,y;size_t count=0;
 while(input>>target>>probe>>energy>>y>>free>>mode){
  if((probe!=genie::kPdgDarkMatter&&probe!=genie::kPdgAntiDarkMatter)||!std::isfinite(energy)||energy<=dm||!std::isfinite(y)||(free!=0&&free!=1)||(mode!=0&&mode!=1))throw std::runtime_error("Invalid diagnostic row");
  genie::InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,std::sqrt(energy*energy-dm*dm),energy));init.TgtPtr()->SetHitNucPdg(0);genie::ProcessInfo proc(genie::kScDarkMatterElectron,genie::kIntDarkMatter);genie::Interaction state(init,proc);state.KinePtr()->Sety(y);if(free)state.SetBit(genie::kIAssumeFreeElectron);
  double value=mode?xs->Integral(&state):xs->XSec(&state,genie::kPSyfE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native result");auto limits=state.PhaseSpace().YLim();
  out<<"{\"value\":"<<value<<",\"lepton_mass\":"<<state.FSPrimLepton()->Mass()<<",\"y_lower\":"<<limits.min<<",\"y_upper\":"<<limits.max<<",\"Z\":"<<state.InitState().Tgt().Z()<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(&state)?"true":"false")<<"}\n";
  if(++count%20==0){out.flush();std::cout<<"Dark-electron native progress "<<count<<'\n'<<std::flush;}
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"Dark-electron native complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
