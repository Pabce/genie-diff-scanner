// Isolated observer for the literal pinned GENIE P33 Paschos-Lalakulich model.
// Source physics remains in the linked GENIE library, unchanged.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream& out,double x){if(std::isfinite(x))out<<x;else out<<"null";}
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("res_p33 Default|ExplicitRESIntegrator|ExplicitNoLegacyChild INPUT NEW_OUTPUT [KEY=VALUE]");
 const std::string profile=argv[1];if(profile!="Default"&&profile!="ExplicitRESIntegrator"&&profile!="ExplicitNoLegacyChild")throw std::runtime_error("Unknown profile");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();auto*config=pool->FindRegistry("genie::P33PaschosLalakulichPXSec","Default");
 if(!config)throw std::runtime_error("Missing default registry");config->UnLock();config->InhibitItemLocks();
 if(profile!="Default"){
  config->Set("FermiConstant",pool->CommonList("Param","WeakInt")->GetDouble("FermiConstant"));
  config->Set("XSec-Integrator",RgAlg("genie::RESXSec","Default"));
 }
 // This legacy child is factory-instantiated despite being unused by XSec.
 // Deleting it defines a diagnostic completion, never advertised Default.
 if(profile=="ExplicitNoLegacyChild"&&!config->DeleteEntry("BaryonResData"))throw std::runtime_error("Expected unresolved legacy child");
 const std::set<std::string> numeric={"FermiConstant","RES-Ma","RES-Mv","CabibboAngle"};
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto pos=arg.rfind('=');if(pos==std::string::npos)throw std::runtime_error("Override lacks value");
  auto key=arg.substr(0,pos),value=arg.substr(pos+1);
  if(numeric.count(key)){double v=std::stod(value);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");config->Set(key,v);}
  else if(key=="TurnOnPauliSuppr")config->Set(key,std::stoi(value)!=0);
  else if(key=="running-gamma")config->Set(key,value);
  else throw std::runtime_error("Unknown override");
 }
 config->RestoreItemLocks();config->Lock();
 const auto*model=AlgFactory::Instance()->GetAlgorithm("genie::P33PaschosLalakulichPXSec","Default");
 const auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);if(!xs)throw std::runtime_error("Missing model");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"profile\":"<<quote(profile)<<",\"registry\":";registry(out,model->GetConfig());
 out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"muon_mass\":"<<constants::kMuonMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"resonance_mass\":"<<utils::res::Mass(kP33_1232)<<",\"resonance_width\":"<<utils::res::Width(kP33_1232)<<",\"fermi_momentum\":0.16,\"small_number\":"<<controls::kASmallNum<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"photon_test\":"<<constants::kPhotontest<<"},\"masses\":{";
 bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"resolved_xml\":{";first=true;for(auto name:{"CommonParam.xml","P33PaschosLalakulichPXSec.xml","RESXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int a,z,hit,probe,current,skip;double e,w,q2;unsigned count=0;
 while(in>>a>>z>>hit>>probe>>current>>e>>w>>q2>>skip){
  if(a<1||z<0||z>a||(hit!=2212&&hit!=2112)||(current!=0&&current!=1)||skip<0||skip>3)throw std::runtime_error("Bad interaction selector");
  const int target=a==1?hit:1000000000+z*10000+a*10;
  std::unique_ptr<Interaction>s(Interaction::RESCC(target,hit,probe,e));if(current==1)s->SetProcInfo(ProcessInfo(kScResonant,kIntWeakNC));
  s->ExclTagPtr()->SetResonance(kP33_1232);s->KinePtr()->SetW(w);s->KinePtr()->SetQ2(q2);
  if(skip&1)s->SetBit(kISkipKinematicChk);
  if(skip&2)s->SetBit(kIAssumeFreeNucleon);
  const bool valid=xs->ValidProcess(s.get())&&xs->ValidKinematics(s.get());double value=xs->XSec(s.get(),kPSWQ2fE);
  const auto&t=s->InitState().Tgt();const int centers=(skip&2)?1:(hit==2212?t.Z():t.N());
  out<<"{\"value\":";number(out,value);out<<",\"finite\":"<<(std::isfinite(value)?"true":"false")<<",\"valid_process\":"<<(xs->ValidProcess(s.get())?"true":"false")<<",\"valid_kinematics\":"<<(valid?"true":"false")<<",\"hit_mass\":"<<t.HitNucMass()<<",\"native_target_a\":"<<t.A()<<",\"native_target_z\":"<<t.Z()<<",\"species_count\":"<<centers<<",\"assume_free\":"<<((skip&2)?"true":"false")<<"}\n";
  if(++count%100==0){out.flush();std::cout<<"P33 rows "<<count<<std::endl;}
 }
 std::cout<<"P33 completed "<<count<<" rows"<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
