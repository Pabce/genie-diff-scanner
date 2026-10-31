// Development-only native structure-function oracle; no GENIE source changes.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/DeepInelastic/XSection/DISStructureFuncModelI.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: dis_structure BY|QPM INPUT OUTPUT [sf:KEY=VALUE|pdf:KEY=VALUE]");
 const std::string model=argv[1];if(model!="BY"&&model!="QPM")throw std::runtime_error("Unsupported model");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();const std::string name=model=="BY"?"BYStrucFunc":"QPMDISStrucFunc";
 auto*sfreg=pool->FindRegistry("genie::"+name,"Default");auto*pdfreg=pool->FindRegistry("genie::BYPDF","Default");
 const std::set<std::string> sfkeys={"CKM-Vcd","CKM-Vcs","CKM-Vud","CKM-Vus","Charm-Mass","PDF-Q2min","LowQ2CutoffF1F2","WeinbergAngle","BY-A","BY-B","BY-CsU","BY-CsD","BY-Cv1U","BY-Cv2U","BY-Cv1D","BY-Cv2D"};
 const std::set<std::string> pdfkeys={"BY-X0","BY-X1","BY-X2","PDF-Q2min"};
 const std::set<std::string> boolkeys={"IncludeR","IncludeNuclMod","Use2016Corrections","Charm-Prod-Off"};
 for(int i=4;i<argc;++i){std::string s=argv[i];auto colon=s.find(':'),eq=s.rfind('=');if(colon==std::string::npos||eq==std::string::npos||colon>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,colon),key=s.substr(colon+1,eq-colon-1),value=s.substr(eq+1);Registry*reg=nullptr;
  if(consumer=="sf")reg=sfreg;else if(consumer=="pdf")reg=pdfreg;else throw std::runtime_error("Unknown consumer");
  reg->UnLock();reg->InhibitItemLocks();
  if(consumer=="sf"&&boolkeys.count(key)){if(value!="True"&&value!="False"&&value!="true"&&value!="false")throw std::runtime_error("Boolean required");reg->Set(key,value=="True"||value=="true");}
  else if(consumer=="sf"&&key=="PDF-Set"){if(value!="BYPDF"&&value!="GRV98LO")throw std::runtime_error("Unsupported PDF selector");reg->Set(key,RgAlg("genie::"+value,"Default"));}
  else {if(!(consumer=="sf"?sfkeys:pdfkeys).count(key))throw std::runtime_error("Unknown numeric key");double v=std::stod(value);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");reg->Set(key,v);}
  reg->RestoreItemLocks();reg->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::"+name,"Default");auto*sf=dynamic_cast<const DISStructureFuncModelI*>(alg);if(!sf)throw std::runtime_error("No native structure model");
 auto*pdf=alg->SubAlg("PDF-Set");std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("Input/output unavailable");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"pdf_algorithm\":"<<quote(pdf->Id().Name())<<",\"pdf_registry\":";registry(out,pdf->GetConfig());
 out<<",\"base_pdf_registry\":";registry(out,(pdf->Id().Name()=="genie::BYPDF"?pdf->SubAlg("Uncorr-PDF-Set"):pdf)->GetConfig());
 out<<",\"constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"lightest_charm_hadron_mass\":"<<constants::kLightestChmHad<<"},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","BYStrucFunc.xml","QPMDISStrucFunc.xml","BYPDF.xml","GRV98LO.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,hit,probe,current,quark,sea,assume,no_nuclear;double x,q2,mass;size_t n=0;
 while(in>>target>>hit>>probe>>current>>x>>q2>>quark>>sea>>assume>>no_nuclear>>mass){
  std::unique_ptr<Interaction> state(current==0?Interaction::DISEM(target,hit,probe,100.):current==1?Interaction::DISCC(target,hit,probe,100.):Interaction::DISNC(target,hit,probe,100.));
  auto*tgt=state->InitStatePtr()->TgtPtr();tgt->SetHitNucP4(TLorentzVector(0,0,0,mass));if(quark){tgt->SetHitQrkPdg(quark);tgt->SetHitSeaQrk(sea!=0);}
  if(assume)state->SetBit(kIAssumeFreeNucleon);if(no_nuclear)state->SetBit(kINoNuclearCorrection);
  state->KinePtr()->Setx(x);state->KinePtr()->SetQ2(q2);sf->Calculate(state.get());
  out<<"{\"values\":["<<sf->F1()<<','<<sf->F2()<<','<<sf->F3()<<','<<sf->F4()<<','<<sf->F5()<<','<<sf->F6()<<"]}\n";
  if(++n%1000==0){out.flush();std::cout<<"Native DIS structure progress "<<n<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Native DIS structure complete "<<n<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
