// Isolated stationary nuclear AhrensDMEL observer. No installed source/XML changes.
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include "Framework/Conventions/Units.h"
#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Physics/NuclearState/FermiMomentumTablePool.h"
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
template<class Tag,typename Tag::type Member>struct PrivateMember{friend typename Tag::type private_member(Tag){return Member;}};
struct TableTag{using type=std::map<int,genie::KF_t> genie::FermiMomentumTable::*;friend type private_member(TableTag);};
template struct PrivateMember<TableTag,&genie::FermiMomentumTable::fKFSets>;
double number(const std::string&s){size_t end=0;double v=std::stod(s,&end);if(end!=s.size()||!std::isfinite(v))throw std::runtime_error("Malformed numeric argument");return v;}
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("dark_elastic_nuclear Velocity0|Velocity2 INPUT NEW_OUTPUT NativeLibrary=PATH DarkMass=VALUE MediatorMass=VALUE Provider=Nominal|LocalFGM|BR [XMLKEY=VALUE] [KF@PDG:p|n=VALUE]");
 std::string config=argv[1];if(config!="Velocity0"&&config!="Velocity2")throw std::runtime_error("Explicit native velocity config required");
 std::map<std::string,std::string> args;
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');if(eq==std::string::npos||!args.emplace(s.substr(0,eq),s.substr(eq+1)).second)throw std::runtime_error("Malformed/duplicate argument");}
 if(!args.count("Provider")||!args.count("NativeLibrary")||!args.count("DarkMass")||!args.count("MediatorMass"))throw std::runtime_error("Explicit optional library and PDG masses required");
 if(gSystem->Load(args.at("NativeLibrary").c_str())<0)throw std::runtime_error("Optional native library unavailable");
 double dm=number(args.at("DarkMass")),med=number(args.at("MediatorMass"));
 if(!std::isfinite(dm)||dm<=0||!std::isfinite(med)||med<=0)throw std::runtime_error("Invalid PDG masses");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("GDM18_00a_00_000");run->SetEventGeneratorList("Default");run->EnableBareXSecPreCalc(false);run->BuildTune();
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 const std::string requested_provider=args.at("Provider");if(requested_provider!="Nominal"&&requested_provider!="LocalFGM"&&requested_provider!="BR")throw std::runtime_error("Invalid provider");
 auto*global=genie::AlgConfigPool::Instance()->GlobalParameterList();
 if(requested_provider!="Nominal"){global->UnLock();global->InhibitItemLocks();global->Set("NuclearModel",RgAlg(requested_provider=="LocalFGM"?"genie::LocalFGM":"genie::FGMBodekRitchie","Default"));global->RestoreItemLocks();global->Lock();}
 const auto provider_id=global->GetAlg("NuclearModel");auto*provider=dynamic_cast<const genie::NuclearModelI*>(genie::AlgFactory::Instance()->GetAlgorithm(provider_id.name,provider_id.config));
 if(!provider)throw std::runtime_error("Actual global provider unavailable");
 const bool local=provider->ModelType(genie::Target())==genie::kNucmLocalFermiGas;
 if((requested_provider=="LocalFGM"&&!local)||(requested_provider!="LocalFGM"&&local))throw std::runtime_error("Unexpected global empty-target branch");
 auto*table=const_cast<genie::FermiMomentumTable*>(genie::FermiMomentumTablePool::Instance()->GetTable("Default"));if(!table)throw std::runtime_error("Missing Default Fermi table");auto&entries=table->*private_member(TableTag{});
 for(const auto&item:args)if(item.first.rfind("KF@",0)==0){auto colon=item.first.find(':');if(colon==std::string::npos)throw std::runtime_error("Malformed table override");std::string ion=item.first.substr(3,colon-3);size_t end=0;int key=std::stoi(ion,&end);auto field=item.first.substr(colon+1);double value=number(item.second);if(end!=ion.size()||!entries.count(key)||(field!="p"&&field!="n")||!(value>0&&value<=.5))throw std::runtime_error("Invalid table override");if(field=="p")entries.at(key).p=value;else entries.at(key).n=value;}
 const double hbarc=genie::constants::kLightSpeed*genie::constants::kPlankConstant/genie::units::fermi;
 auto*pdg=genie::PDGLibrary::Instance();pdg->AddDarkMatter(dm,med/dm);
 // The application helper creates only the particle. Explicitly record the
 // standard ROOT antiparticle extension for the source-supported anti-DM branch.
 if(!pdg->Find(genie::kPdgAntiDarkMatter,false))pdg->DBase()->AddAntiParticle("chi_dm_bar",genie::kPdgAntiDarkMatter);
 if(!pdg->Find(genie::kPdgAntiDarkMatter,false))throw std::runtime_error("Antiparticle PDG extension failed");
 auto*reg=genie::AlgConfigPool::Instance()->FindRegistry("genie::AhrensDMELPXSec",config);if(!reg)throw std::runtime_error("Native registry missing");
 const std::set<std::string> keys={"ZpCoupling","DarkLeftCharge","DarkRightCharge","DarkScalarCharge","UpLeftCharge","UpRightCharge","DownLeftCharge","DownRightCharge","StrangeLeftCharge","StrangeRightCharge","QEL-Ma","QEL-Mv","DMEL-Mp","DMEL-Mpi","DMEL-Meta","AnomMagnMoment-P","AnomMagnMoment-N","AxialVectorSpin-u","AxialVectorSpin-d","AxialVectorSpin-s"};
 for(const auto&item:args){if(item.first=="NativeLibrary"||item.first=="DarkMass"||item.first=="MediatorMass"||item.first=="Provider"||item.first.rfind("KF@",0)==0)continue;if(!keys.count(item.first))throw std::runtime_error("Unsupported override");double v=number(item.second);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");reg->UnLock();reg->InhibitItemLocks();reg->Set(item.first,v);reg->RestoreItemLocks();reg->Lock();}
 auto*alg=genie::AlgFactory::Instance()->GetAlgorithm("genie::AhrensDMELPXSec",config);auto*xs=dynamic_cast<const genie::XSecAlgorithmI*>(alg);if(!xs||alg->Id().Name()!="genie::AhrensDMELPXSec"||alg->Id().Config()!=config)throw std::runtime_error("Native optional factory identity mismatch");
 std::ifstream input(argv[2]);std::ofstream out(argv[3]);if(!input||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"configuration\":"<<quote(config)<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"dark_mass\":"<<pdg->Find(genie::kPdgDarkMatter)->Mass()<<",\"mediator_mass\":"<<pdg->Find(genie::kPdgMediator)->Mass()<<",\"electron_mass\":"<<genie::constants::kElectronMass<<",\"epsilon\":"<<genie::controls::kASmallNum<<",\"antiparticle_pdg_extension\":true,\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","AhrensDMELPXSec.xml","DMELXSec.xml","ModelConfiguration.xml","FermiMomentumTables.xml","LocalFGM.xml","FGMBodekRitchie.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(genie::utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"provider\":"<<quote(provider_id.name)<<",\"provider_config\":"<<quote(provider_id.config)<<",\"lfg_empty_target\":"<<(local?"true":"false")<<",\"provider_registry\":";registry(out,provider->GetConfig());out<<",\"hbarc\":"<<hbarc<<",\"table_entries\":{";first=true;for(const auto&e:entries){if(!first)out<<',';first=false;out<<quote(std::to_string(e.first))<<":["<<e.second.p<<','<<e.second.n<<']';}out<<"}}\n";
 int target,hit,probe,freebit;double energy,q2,radius;size_t count=0;std::string line;
 while(std::getline(input,line)){
  std::istringstream row(line);std::string extra;if(!(row>>target>>hit>>probe>>energy>>q2>>radius>>freebit)||(row>>extra))throw std::runtime_error("Exactly seven row fields required");
  const int a=(target/10)%1000,z=(target/10000)%1000,n=a-z;
  if(target/100000000!=10||a<3||z<1||z>=a||!pdg->Find(target,false)||(hit!=2212&&hit!=2112)||(probe!=genie::kPdgDarkMatter&&probe!=genie::kPdgAntiDarkMatter)||!std::isfinite(energy)||energy<=dm||!std::isfinite(q2)||q2<0||!std::isfinite(radius)||radius<0||(freebit!=0&&freebit!=1))throw std::runtime_error("Invalid diagnostic row");
  genie::InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,std::sqrt(energy*energy-dm*dm),energy));init.TgtPtr()->SetHitNucPdg(hit);init.TgtPtr()->SetHitNucP4(TLorentzVector(0,0,0,pdg->Find(hit)->Mass()));init.TgtPtr()->SetHitNucPosition(radius);
  genie::ProcessInfo proc(genie::kScDarkMatterElastic,genie::kIntDarkMatter);genie::Interaction state(init,proc);state.KinePtr()->SetQ2(q2);if(freebit)state.SetBit(genie::kIAssumeFreeNucleon);
  double value=xs->XSec(&state,genie::kPSQ2fE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native result");auto limits=state.PhaseSpace().Q2Lim();
  state.SetBit(genie::kIAssumeFreeNucleon);double free_value=xs->XSec(&state,genie::kPSQ2fE);state.ResetBit(genie::kIAssumeFreeNucleon);
  const double kf=local?std::pow(3*genie::constants::kPi2*(hit==2212?z:n)*genie::utils::nuclear::Density(radius,a),1./3.)*hbarc:table->FindClosestKF(target,hit);
  int selected=0;if(!local){if(entries.count(target))selected=target;else{int best=9999;for(const auto&e:entries){int delta=std::abs((e.first/10000)%1000-z);if(delta<best){best=delta;selected=e.first;}}}}
  double suppression=q2>0?genie::utils::nuclear::NuclQELXSecSuppression("Default",.5,&state):1.;
  out<<"{\"value\":"<<value<<",\"free_value\":"<<free_value<<",\"suppression\":"<<suppression<<",\"fermi_momentum\":"<<kf<<",\"selected_table_key\":"<<selected<<",\"count\":"<<(hit==2212?z:n)<<",\"dark_mass\":"<<state.FSPrimLepton()->Mass()<<",\"hit_mass\":"<<state.InitState().Tgt().HitNucMass()<<",\"q2_lower\":"<<limits.min<<",\"q2_upper\":"<<limits.max<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(&state)?"true":"false")<<",\"assume_free_nucleon\":"<<(freebit?"true":"false")<<"}\n";
  if(++count%20==0){out.flush();std::cout<<"Dark-elastic nuclear progress "<<count<<'\n'<<std::flush;}
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"Dark-elastic native complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
