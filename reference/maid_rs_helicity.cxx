// Linked owning MAID RS-provider observer. GENIE b230cbdd; no copied equations.
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Physics/Resonance/XSection/RSHelicityAmplModelI.h"
#define protected public
#include "Physics/Resonance/XSection/MAIDHelicityAmplModelEMp.h"
#undef protected
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream&out,double x){if(std::isfinite(x))out<<x;else out<<"null";}
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("maid_rs_helicity p:CONFIG|n:CONFIG INPUT NEW_OUTPUT [KEY=VALUE]");
 const std::string selector=argv[1];if(selector.size()<3||selector[1]!=':'||(selector[0]!='p'&&selector[0]!='n'))throw std::runtime_error("Explicit target/profile required");
 const bool neutron=selector[0]=='n';const std::string profile=selector.substr(2);
 if(profile!="RSOriginal"&&profile!="RSOriginalP33"&&profile!="RSOriginalP33-QStar")throw std::runtime_error("Unknown named RS profile");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient overrides");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11m_00_000");run->SetEventGeneratorList("EM");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::string algorithm=neutron?"genie::MAIDHelicityAmplModelEMn":"genie::MAIDHelicityAmplModelEMp";
 auto*config=AlgConfigPool::Instance()->FindRegistry(algorithm,profile);if(!config)throw std::runtime_error("Missing native registry");config->UnLock();config->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto eq=arg.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");const std::string key=arg.substr(0,eq);const double value=std::stod(arg.substr(eq+1));if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");config->Set(key,value);}
 config->RestoreItemLocks();config->Lock();
 const auto*model=dynamic_cast<const MAIDHelicityAmplModelEMp*>(AlgFactory::Instance()->GetAlgorithm(algorithm,profile));
 if(!model||model->fUseNeutronAmplitudes!=neutron||!model->fRSHelicityAmplModel)throw std::runtime_error("Actual provider mismatch");
 const std::string rs_algorithm=neutron?"genie::RSHelicityAmplModelEMn":"genie::RSHelicityAmplModelEMp";
 if(model->fRSHelicityAmplModel->Id().Name()!=rs_algorithm||model->fRSHelicityAmplModel->Id().Config()!="Default")throw std::runtime_error("Actual nested RS child mismatch");
 if(model->fAmplitudeSource!=(profile=="RSOriginal"?"RSOriginal":"RSOriginalP33")||model->fRSQConvention!=(profile=="RSOriginalP33-QStar"?"QStar":"RSLab"))throw std::runtime_error("Actual source/convention mismatch");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"tune\":\"G21_11m_00_000\",\"algorithm\":"<<quote(algorithm)<<",\"profile\":"<<quote(profile)<<",\"neutron\":"<<(neutron?"true":"false")<<",\"amplitude_source\":"<<quote(model->fAmplitudeSource)<<",\"q_convention\":"<<quote(model->fRSQConvention)<<",\"registry\":";registry(out,model->GetConfig());out<<",\"child_algorithm\":"<<quote(rs_algorithm)<<",\"child_registry\":";registry(out,model->fRSHelicityAmplModel->GetConfig());
 out<<",\"parameters\":{\"DeltaMass\":"<<model->fDeltaMass<<",\"RSVectorMass\":"<<model->fRSVectorMass<<",\"RES-Omega\":"<<model->fRSOmega<<",\"RES-Zeta\":"<<model->fRSZeta<<",\"RSOriginalPhase\":"<<model->fRSOriginalPhase<<"},\"alpha\":"<<constants::kAem<<",\"resolved_xml\":{";bool first=true;
 for(auto name:{"CommonParam.xml","MAIDHelicityAmplModelEMp.xml","MAIDHelicityAmplModelEMn.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 std::string resonance;double w,q;unsigned count=0;const int hit=neutron?2112:2212,ion=neutron?1000000010:1000010010;
 while(in>>resonance>>w>>q){
  auto res=utils::res::FromString(resonance.c_str());if(res==kNoResonance||!std::isfinite(w)||!std::isfinite(q)||w<=0||q<0)throw std::runtime_error("Invalid row");
  std::unique_ptr<Interaction>state(Interaction::RESEM(ion,hit,11,10.));state->ExclTagPtr()->SetResonance(res);state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q);
  const auto&a=model->Compute(state.get());out<<"{\"resonance\":"<<quote(resonance)<<",\"w\":"<<w<<",\"q2\":"<<q<<",\"mass\":"<<state->InitState().Tgt().HitNucMass()<<",\"pole_mass\":"<<utils::res::Mass(res)<<",\"index\":"<<utils::res::ResonanceIndex(res)<<",\"native_valid\":"<<(a.IsValid()?"true":"false")<<",\"values\":[";first=true;
  for(double x:{a.AmplA12(),a.AmplA32(),a.AmplS12(),a.AmpMinus1(),a.AmpPlus1(),a.AmpMinus3(),a.AmpPlus3(),a.Amp0Minus(),a.Amp0Plus()}){if(!first)out<<',';first=false;number(out,x);}out<<"]}\n";
  if(++count%64==0){out.flush();std::cout<<"MAID RS provider rows "<<count<<std::endl;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");std::cout<<"MAID RS provider completed "<<count<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
