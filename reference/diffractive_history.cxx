// Bounded native state-history diagnostic; no GENIE mutation or physics fix.
#include <fstream>
#include <memory>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc!=4||std::string(argv[1])!="ReinDFRHistory"||std::ifstream(argv[3]).good())throw std::runtime_error("diffractive_history ReinDFRHistory INPUT NEW_OUTPUT");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DFR");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*model=AlgFactory::Instance()->GetAlgorithm("genie::ReinDFRPXSec","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);if(!xs)throw std::runtime_error("Missing Rein DFR");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O failure");out<<std::setprecision(17);
 out<<"{\"registry\":";registry(out,model->GetConfig());out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());out<<",\"resolved_xml\":{";bool first=true;
 for(auto n:{"CommonParam.xml","ReinDFRPXSec.xml","DFRXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";double e,x,y,t,bx,by,bt;size_t count=0;
 while(in>>e>>x>>y>>t>>bx>>by>>bt){
  std::unique_ptr<Interaction>fresh(Interaction::DFRCC(1000010010,2212,14,e)),history(Interaction::DFRCC(1000010010,2212,14,e));
  auto set=[](Interaction*s,double xx,double yy,double tt){s->KinePtr()->Setx(xx);s->KinePtr()->Sety(yy);s->KinePtr()->Sett(tt);};
  set(fresh.get(),x,y,t);double clean=xs->XSec(fresh.get(),kPSxytfE);
  set(history.get(),bx,by,bt);double previous=xs->XSec(history.get(),kPSxytfE);double stored=history->Kine().W();
  set(history.get(),x,y,t);double after=xs->XSec(history.get(),kPSxytfE);double repeated=xs->XSec(history.get(),kPSxytfE);
  out<<"{\"target_A\":"<<fresh->InitState().Tgt().A()<<",\"target_Z\":"<<fresh->InitState().Tgt().Z()<<",\"valid_process\":"<<(xs->ValidProcess(fresh.get())?"true":"false")<<",\"fresh\":"<<clean<<",\"previous\":"<<previous<<",\"previous_stored_W\":"<<stored<<",\"after_previous\":"<<after<<",\"repeated\":"<<repeated<<"}\n";++count;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"Rein DFR history diagnostic complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
