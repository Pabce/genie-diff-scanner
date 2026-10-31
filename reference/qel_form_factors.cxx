// Development-only native provider oracle. GENIE sources remain unmodified.
// Algorithms: GENIE Collaboration, C. Andreopoulos, I. Kakorin, B. Coopersmith.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <vector>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/QuasiElastic/XSection/QELFormFactorsModelI.h"
#include "Physics/QuasiElastic/XSection/ELFormFactorsModelI.h"
#include "Physics/QuasiElastic/XSection/TransverseEnhancementFFModel.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: qel_form_factors all|TEdefault|TEcustom INPUT OUTPUT [KEY=VALUE ...]");
 const std::string mode=argv[1];if(mode!="all"&&mode!="TEdefault"&&mode!="TEcustom")throw std::runtime_error("Unknown profile");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient native override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 Registry custom;custom.Set("ExplicitDiagnosticMap",true);
 auto*tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");
  const std::string key=s.substr(0,eq);const double value=std::stod(s.substr(eq+1));if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");
  if(mode=="TEcustom"&&key.rfind("MagFF_RT_",0)==0)custom.Set(key,value);else tunable->Set(key,value);
 }
 tunable->RestoreItemLocks();tunable->Lock();
 auto*factory=AlgFactory::Instance();
 std::vector<const Algorithm*> providers;
 for(auto pair:std::vector<std::pair<std::string,std::string>>{{"LwlynSmithFFCC","Dipole"},{"LwlynSmithFFNC","Default"},{"MKFFCC","Default"},{"MKFFEM","Default"}})
  providers.push_back(factory->GetAlgorithm("genie::"+pair.first,pair.second));
 auto*base=dynamic_cast<const ELFormFactorsModelI*>(factory->GetAlgorithm("genie::BBA07ELFormFactorsModel","Default"));
 std::unique_ptr<TransverseEnhancementFFModel> owned;const TransverseEnhancementFFModel*enhancement=nullptr;
 if(mode=="TEcustom"){owned.reset(new TransverseEnhancementFFModel());owned->Configure(custom);enhancement=owned.get();}
 else enhancement=dynamic_cast<const TransverseEnhancementFFModel*>(factory->GetAlgorithm("genie::TransverseEnhancementFFModel","Default"));
 enhancement->SetElFFBaseModel(base);
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("Input/output failure");out<<std::setprecision(17);
 out<<"{\"profile\":"<<quote(mode)<<",\"providers\":[";
 for(size_t i=0;i<providers.size();++i){if(i)out<<',';const auto*p=providers[i];out<<"{\"algorithm\":"<<quote(p->Id().Name())<<",\"config\":"<<quote(p->Id().Config())<<",\"registry\":";registry(out,p->GetConfig());
  out<<",\"elastic_registry\":";registry(out,p->SubAlg("ElasticFormFactorsModel")->GetConfig());
  if(i!=3){out<<",\"axial_registry\":";registry(out,p->SubAlg("AxialFormFactorModel")->GetConfig());}out<<'}';
 }
 out<<"],\"te_registry\":";registry(out,enhancement->GetConfig());out<<",\"base_registry\":";registry(out,base->GetConfig());
 out<<",\"masses\":{\"2212\":"<<PDGLibrary::Instance()->Find(2212)->Mass()<<",\"2112\":"<<PDGLibrary::Instance()->Find(2112)->Mass()<<"},\"pion_mass\":"<<constants::kPionMass<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","LwlynSmithFFCC.xml","LwlynSmithFFNC.xml","MKFFCC.xml","MKFFEM.xml","BBA07ELFormFactorsModel.xml","GalsterELFormFactorsModel.xml","DipoleAxialFormFactorModel.xml","TransverseEnhancementFFModel.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int provider,target,hit,probe;double energy,q2;size_t n=0;
 while(in>>provider>>target>>hit>>probe>>energy>>q2){
  if(provider<0||provider>3||!std::isfinite(q2)||q2<0||energy<=0)throw std::runtime_error("Invalid row");
  std::unique_ptr<Interaction> state(provider==1?Interaction::QELNC(target,hit,probe,energy):provider==3?Interaction::QELEM(target,hit,probe,energy):Interaction::QELCC(target,hit,probe,energy));state->KinePtr()->SetQ2(q2);
  std::vector<double> values;
  if(mode=="all"){auto*p=dynamic_cast<const QELFormFactorsModelI*>(providers[provider]);values={p->F1V(state.get()),p->xiF2V(state.get()),p->FA(state.get()),p->Fp(state.get())};}
  else values={enhancement->Gep(state.get()),enhancement->Gmp(state.get()),enhancement->Gen(state.get()),enhancement->Gmn(state.get())};
  out<<"{\"value\":[";for(size_t i=0;i<values.size();++i){if(i)out<<',';if(std::isfinite(values[i]))out<<values[i];else out<<"null";}out<<"]}\n";
  if(++n%1000==0){out.flush();std::cout<<"Provider oracle progress "<<n<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Provider oracle completed "<<n<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
