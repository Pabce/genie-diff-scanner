// Development-only direct AGKY multiplicity oracle; no event generation.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <TH1D.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/Hadronization/AGKYLowW2019.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
// Explicit member-pointer instantiation observes the existing linked private
// method; no GENIE header, object field, binary or model equation is modified.
struct MultiplicityAccess {
 using type=TH1D* (AGKYLowW2019::*)(const Interaction*,Option_t*) const;
 friend type private_method(MultiplicityAccess);
};
template<typename Tag,typename Tag::type Method> struct PrivateMethod {
 friend typename Tag::type private_method(Tag){return Method;}
};
template struct PrivateMethod<MultiplicityAccess,&AGKYLowW2019::MultiplicityProb>;
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="AGKY")throw std::runtime_error("usage: agky_kno AGKY INPUT OUTPUT [KEY=VALUE]");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 std::set<std::string> keys={"Wcut"};
 for(auto sp:{"vp","vn","vbp","vbn"}){
  for(auto name:{"Alpha","Beta","LevyC"})keys.insert(std::string("KNO-")+name+"-"+sp);
  for(auto current:{"CC","NC","EM"})for(auto n:{"2","3"})keys.insert(std::string("DIS-HMultWgt-")+sp+"-"+current+"-m"+n);
 }
 auto*registry_ptr=AlgConfigPool::Instance()->FindRegistry("genie::AGKYLowW2019","Default");
 if(!registry_ptr)throw std::runtime_error("Missing AGKY registry");
 registry_ptr->UnLock();registry_ptr->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string argument=argv[i];auto eq=argument.find('=');auto key=argument.substr(0,eq);
  if(eq==std::string::npos||!keys.count(key))throw std::runtime_error("Unsupported override");
  double value=std::stod(argument.substr(eq+1));if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");registry_ptr->Set(key,value);
 }
 registry_ptr->RestoreItemLocks();registry_ptr->Lock();
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::AGKYLowW2019","Default");
 auto*model=dynamic_cast<const AGKYLowW2019*>(alg);if(!model)throw std::runtime_error("Missing AGKY model");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("Input/output unavailable");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());
 out<<",\"constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"pion_mass\":"<<constants::kPionMass<<"},\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","AGKYLowW2019.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"cap_contract\":\"fForceNeuGenLimit is uninitialized in pinned source; maxmult<=10 is cap-invariant\"}\n";
 int hit,probe,current,charm,low,renormalize;double w;size_t count=0;
 while(in>>hit>>probe>>current>>w>>charm>>low>>renormalize){
  if(current<0||current>2||!std::isfinite(w))throw std::runtime_error("Invalid row");
  std::unique_ptr<Interaction> state(current==0?Interaction::DISEM(1000060120,hit,probe,20.):current==1?Interaction::DISCC(1000060120,hit,probe,20.):Interaction::DISNC(1000060120,hit,probe,20.));
  state->KinePtr()->SetW(w);if(charm)state->ExclTagPtr()->SetCharm();
  std::string option=(low?"+LowMultSuppr":"");if(renormalize)option+="+Renormalize";
  std::unique_ptr<TH1D> histogram((model->*private_method(MultiplicityAccess{}))(state.get(),option.c_str()));
  out<<"{\"has_histogram\":"<<(histogram?"true":"false")<<",\"bins\":"<<(histogram?histogram->GetNbinsX():0)<<",\"values\":[";
  for(int n=2;n<=18;++n){if(n>2)out<<',';double v=histogram&&n<=histogram->GetNbinsX()+1?histogram->GetBinContent(histogram->FindBin(n)):0.;if(std::isfinite(v))out<<v;else out<<"null";}
  out<<"]}\n";
  if(++count%1000==0){out.flush();std::cout<<"Native AGKY progress "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");out.flush();if(!out)throw std::runtime_error("Output flush failed");
 // All physics calls and row-local destructors completed. As in the original
 // KNO oracle, bypass unrelated ROOT/AlgFactory global teardown after flushing.
 std::cout<<"Native AGKY complete "<<count<<" rows\n"<<std::flush;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n'<<std::flush;std::_Exit(2);}
