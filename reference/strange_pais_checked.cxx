// Development observer for actual Pais/DeltaS providers; no GENIE source edits.
#include <cmath>
#include <fstream>
#include <memory>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/QuasiElastic/XSection/QELFormFactorsModelI.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="Pais"||std::ifstream(argv[3]).good())throw std::runtime_error("strange_pais Pais INPUT NEW_OUTPUT [XML=VALUE]");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Malformed override");double v=std::stod(s.substr(eq+1));if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");tunable->Set(s.substr(0,eq),v);}
 tunable->RestoreItemLocks();tunable->Lock();
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::PaisQELLambdaPXSec","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);
 auto*ff=dynamic_cast<const QELFormFactorsModelI*>(alg->SubAlg("FormFactorsAlg"));if(!xs||!ff)throw std::runtime_error("Missing actual native providers");
 auto*el=ff->SubAlg("ElasticFormFactorsModel");auto*ax=ff->SubAlg("AxialFormFactorModel");
 if(ff->Id().Name()!="genie::LwlynSmithFFDeltaS"||ff->Id().Config()!="Default"||el->Id().Config()!="Default"||ax->Id().Config()!="Default")throw std::runtime_error("Unexpected resolved provider identity");
 if(el->Id().Name()!="genie::BBA07ELFormFactorsModel"||ax->Id().Name()!="genie::DipoleAxialFormFactorModel"||ff->GetConfig().GetBool("UseElFFTransverseEnhancement"))throw std::runtime_error("Unexpected baseline child selection");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO error");out<<std::setprecision(17);
 out<<"{\"ff_algorithm\":"<<quote(ff->Id().Name())<<",\"ff_config\":"<<quote(ff->Id().Config())<<",\"elastic_algorithm\":"<<quote(el->Id().Name())<<",\"elastic_config\":"<<quote(el->Id().Config())<<",\"axial_algorithm\":"<<quote(ax->Id().Name())<<",\"axial_config\":"<<quote(ax->Id().Config())<<",\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"ff_registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,el->GetConfig());out<<",\"axial_registry\":";registry(out,ax->GetConfig());out<<",\"gf\":"<<constants::kGF<<",\"pion_mass\":"<<constants::kPionMass<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","master_config.xml","ModelConfiguration.xml","PaisQELLambdaPXSec.xml","LwlynSmithFFDeltaS.xml","BBA07ELFormFactorsModel.xml","DipoleAxialFormFactorModel.xml","QELXSec.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,hit,probe,current,hyperon,free;double e,q;size_t n=0;
 while(in>>target>>hit>>probe>>current>>hyperon>>e>>q>>free){
  if((hit!=2212&&hit!=2112)||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||(current!=0&&current!=1)||(hyperon!=3112&&hyperon!=3122&&hyperon!=3212)||!std::isfinite(e)||e<=0||!std::isfinite(q)||q<0||(free!=0&&free!=1))throw std::runtime_error("Invalid state");
  std::unique_ptr<Interaction>s(current==0?Interaction::QELCC(target,hit,probe,e):Interaction::QELNC(target,hit,probe,e));s->ExclTagPtr()->SetStrange(hyperon);s->KinePtr()->SetQ2(q);if(free)s->SetBit(kIAssumeFreeNucleon);
  double v=xs->XSec(s.get(),kPSQ2fE);double a[]={ff->F1V(s.get()),ff->xiF2V(s.get()),ff->FA(s.get()),ff->Fp(s.get())};if(!std::isfinite(v))throw std::runtime_error("Nonfinite density");for(double x:a)if(!std::isfinite(x))throw std::runtime_error("Nonfinite form factor");
  out<<"{\"value\":"<<v<<",\"form_factors\":["<<a[0]<<','<<a[1]<<','<<a[2]<<','<<a[3]<<"],\"valid_process\":"<<(xs->ValidProcess(s.get())?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(s.get())?"true":"false")<<",\"hit_mass\":"<<s->InitState().Tgt().HitNucMass()<<",\"hyperon_mass\":"<<PDGLibrary::Instance()->Find(hyperon)->Mass()<<",\"lepton_mass\":"<<s->FSPrimLepton()->Mass()<<",\"target_A\":"<<s->InitState().Tgt().A()<<",\"target_Z\":"<<s->InitState().Tgt().Z()<<"}\n";
  if(++n%250==0){out.flush();std::cout<<"Pais rows "<<n<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Pais completed "<<n<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
