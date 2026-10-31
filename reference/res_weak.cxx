// Development-only independent native weak-resonance amplitude reference.
// GENIE Collaboration / Costas Andreopoulos. No native source is modified.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <vector>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Physics/Resonance/XSection/RSHelicityAmplModelI.h"
#include "Physics/Resonance/XSection/RSHelicityAmpl.h"
#include "Physics/Resonance/XSection/FKR.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="helicity")throw std::runtime_error("usage: res_weak helicity INPUT OUTPUT [WeinbergAngle=VALUE]");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=AlgConfigPool::Instance()->CommonList("Param","Tunable");reg->UnLock();reg->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');if(s.substr(0,eq)!="WeinbergAngle")throw std::runtime_error("Unknown override");reg->Set("WeinbergAngle",std::stod(s.substr(eq+1)));}reg->RestoreItemLocks();reg->Lock();
 std::vector<const RSHelicityAmplModelI*> models;
 for(auto name:{"CC","NCp","NCn"})models.push_back(dynamic_cast<const RSHelicityAmplModelI*>(AlgFactory::Instance()->GetAlgorithm(std::string("genie::RSHelicityAmplModel")+name,"Default")));
 const char* names[]={"P33(1232)","S11(1535)","D13(1520)","S11(1650)","D13(1700)","D15(1675)","S31(1620)","D33(1700)","P11(1440)","P33(1600)","P13(1720)","F15(1680)","P31(1910)","P33(1920)","F35(1905)","F37(1950)","P11(1710)","F17(1970)"};
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"registries\":[";for(int i=0;i<3;++i){if(i)out<<',';registry(out,models[i]->GetConfig());}
 out<<"],\"resolved_xml\":{";bool first=true;for(auto name:{"CommonParam.xml","RSHelicityAmplModelCC.xml","RSHelicityAmplModelNCp.xml","RSHelicityAmplModelNCn.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int current,resonance;FKR f;size_t count=0;
 while(in>>current>>resonance>>f.Lamda>>f.Rminus>>f.Rplus>>f.Tminus>>f.Tplus>>f.S>>f.B>>f.C>>f.R>>f.T){
  if(current<0||current>2||resonance<0||resonance>17)throw std::runtime_error("Invalid selector");
  const auto&a=models[current]->Compute(utils::res::FromString(names[resonance]),f);
  out<<"{\"value\":["<<a.AmpMinus1()<<','<<a.AmpPlus1()<<','<<a.AmpMinus3()<<','<<a.AmpPlus3()<<','<<a.Amp0Minus()<<','<<a.Amp0Plus()<<"]}\n";
  if(++count%1000==0){out.flush();std::cout<<"Native weak helicity progress "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"Weak helicity complete "<<count<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
