// Development-only QPMDMDIS observer with explicit optional runtime and consumers.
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
#include "Framework/Utils/KineUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/DeepInelastic/XSection/DISStructureFuncModelI.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("dark_dis Velocity0|Velocity2 INPUT NEW_OUTPUT NativeLibrary=PATH DarkMass=V MediatorMass=V [SFModel=BY|QPM] [own:KEY=V|sf:KEY=V|pdf:KEY=V]");
 std::string config=argv[1];if(config!="Velocity0"&&config!="Velocity2")throw std::runtime_error("Explicit native velocity config required");std::map<std::string,std::string> args;
 for(int i=4;i<argc;++i){std::string a=argv[i];auto eq=a.find('=');if(eq==std::string::npos||!args.emplace(a.substr(0,eq),a.substr(eq+1)).second)throw std::runtime_error("Malformed/duplicate override");}
 for(auto k:{"NativeLibrary","DarkMass","MediatorMass"})if(!args.count(k))throw std::runtime_error("Explicit runtime/masses required");
 if(gSystem->Load(args.at("NativeLibrary").c_str())<0)throw std::runtime_error("Optional library load failed");double dm=std::stod(args.at("DarkMass")),med=std::stod(args.at("MediatorMass"));if(!std::isfinite(dm)||dm<=0||!std::isfinite(med)||med<=0)throw std::runtime_error("Invalid PDG masses");
 auto*run=RunOpt::Instance();run->SetTuneName("GDM18_00a_00_000");run->SetEventGeneratorList("Default");run->EnableBareXSecPreCalc(false);run->BuildTune();auto*pdg=PDGLibrary::Instance();pdg->AddDarkMatter(dm,med/dm);if(!pdg->Find(kPdgAntiDarkMatter,false))pdg->DBase()->AddAntiParticle("chi_dm_bar",kPdgAntiDarkMatter);if(!pdg->Find(kPdgAntiDarkMatter,false))throw std::runtime_error("Antiparticle extension failed");
 std::string sfmodel=args.count("SFModel")?args.at("SFModel"):"BY";if(sfmodel!="BY"&&sfmodel!="QPM")throw std::runtime_error("Unsupported SF model");std::string sfname=sfmodel=="BY"?"genie::BYStrucFunc":"genie::QPMDISStrucFunc";auto*pool=AlgConfigPool::Instance();auto*own=pool->FindRegistry("genie::QPMDMDISPXSec",config);auto*sr=pool->FindRegistry(sfname,"Default");auto*pr=pool->FindRegistry("genie::BYPDF","Default");if(!own||!sr||!pr)throw std::runtime_error("Missing registry");
 own->UnLock();own->InhibitItemLocks();own->Set("SFAlg",RgAlg(sfname,"Default"));own->Set("UseCache",false);own->RestoreItemLocks();own->Lock();
 const std::set<std::string> ok={"DIS-CC-XSecScale","DIS-NC-XSecScale","DIS-EM-XSecScale","WeinbergAngle","ZpCoupling","DarkLeftCharge","DarkRightCharge","DarkScalarCharge"},sk={"CKM-Vcd","CKM-Vcs","CKM-Vud","CKM-Vus","Charm-Mass","PDF-Q2min","LowQ2CutoffF1F2","WeinbergAngle","BY-A","BY-B","BY-CsU","BY-CsD","BY-Cv1U","BY-Cv2U","BY-Cv1D","BY-Cv2D"},pk={"BY-X0","BY-X1","BY-X2","PDF-Q2min"},bk={"IncludeR","IncludeNuclMod","Use2016Corrections","Charm-Prod-Off"};
 for(const auto& item:args){if(item.first=="NativeLibrary"||item.first=="DarkMass"||item.first=="MediatorMass"||item.first=="SFModel")continue;auto colon=item.first.find(':');if(colon==std::string::npos)throw std::runtime_error("Consumer prefix required");std::string consumer=item.first.substr(0,colon),key=item.first.substr(colon+1),value=item.second;Registry*r=consumer=="own"?own:consumer=="sf"?sr:consumer=="pdf"?pr:nullptr;if(!r)throw std::runtime_error("Unknown consumer");r->UnLock();r->InhibitItemLocks();
  if(consumer=="sf"&&bk.count(key)){if(value!="True"&&value!="False")throw std::runtime_error("Explicit boolean required");r->Set(key,value=="True");}
  else if(consumer=="sf"&&key=="PDF-Set"){if(value!="BYPDF"&&value!="GRV98LO")throw std::runtime_error("Unsupported PDF selector");r->Set(key,RgAlg("genie::"+value,"Default"));}
  else{if(!(consumer=="own"?ok:consumer=="sf"?sk:pk).count(key))throw std::runtime_error("Unknown numeric key");double v=std::stod(value);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");r->Set(key,v);}r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::QPMDMDISPXSec",config);auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs||alg->Id().Name()!="genie::QPMDMDISPXSec"||alg->Id().Config()!=config)throw std::runtime_error("Parent identity mismatch");auto*sa=alg->SubAlg("SFAlg");auto*sf=dynamic_cast<const DISStructureFuncModelI*>(sa);auto*pdf=sa->SubAlg("PDF-Set");std::string expected_pdf=args.count("sf:PDF-Set")?"genie::"+args.at("sf:PDF-Set"):"genie::BYPDF";if(!pdf||pdf->Id().Name()!=expected_pdf||pdf->Id().Config()!="Default")throw std::runtime_error("Resolved PDF identity mismatch");auto*ca=alg->SubAlg("CharmXSec");auto*charm=dynamic_cast<const XSecAlgorithmI*>(ca);
 if(!sf||sa->Id().Name()!=sfname||sa->Id().Config()!="Default"||!charm||ca->Id().Name()!="genie::AivazisCharmPXSecLO"||ca->Id().Config()!="CC-Default")throw std::runtime_error("Resolved provider mismatch");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"configuration\":"<<quote(config)<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"sf_algorithm\":"<<quote(sa->Id().Name())<<",\"sf_registry\":";registry(out,sa->GetConfig());out<<",\"pdf_algorithm\":"<<quote(pdf->Id().Name())<<",\"pdf_registry\":";registry(out,pdf->GetConfig());out<<",\"charm_algorithm\":"<<quote(ca->Id().Name())<<",\"charm_registry\":";registry(out,ca->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"dark_mass\":"<<pdg->Find(kPdgDarkMatter)->Mass()<<",\"mediator_mass\":"<<pdg->Find(kPdgMediator)->Mass()<<",\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"lightest_charm_hadron_mass\":"<<constants::kLightestChmHad<<",\"photon_test_mass\":"<<constants::kPhotontest<<",\"epsilon\":"<<controls::kASmallNum<<",\"antiparticle_pdg_extension\":true,\"resolved_xml\":{";bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","ModelConfiguration.xml","QPMDMDISPXSec.xml","DMDISXSec.xml","BYStrucFunc.xml","QPMDISStrucFunc.xml","BYPDF.xml","GRV98LO.xml","AivazisCharmPXSecLO.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,hit,probe,assume,no_nuclear,quark,sea;double energy,x,y;size_t count=0;
 while(in>>target>>hit>>probe>>energy>>x>>y>>assume>>no_nuclear>>quark>>sea){
  if((assume!=0&&assume!=1)||(no_nuclear!=0&&no_nuclear!=1)||(sea!=0&&sea!=1)||(hit!=2212&&hit!=2112)||(probe!=kPdgDarkMatter&&probe!=kPdgAntiDarkMatter)||!std::isfinite(energy)||energy<=dm||!std::isfinite(x)||!std::isfinite(y)||x<=0||x>1||y<=0||y>=1)throw std::runtime_error("Invalid diagnostic row");double momentum=std::sqrt(energy*energy-dm*dm);if(!std::isfinite(momentum))throw std::runtime_error("Nonfinite derived incoming momentum");InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,momentum,energy));init.TgtPtr()->SetHitNucPdg(hit);Interaction state(init,ProcessInfo(kScDarkMatterDeepInelastic,kIntDarkMatter));auto*t=state.InitStatePtr()->TgtPtr();if(quark){t->SetHitQrkPdg(quark);t->SetHitSeaQrk(sea!=0);}if(assume)state.SetBit(kIAssumeFreeNucleon);if(no_nuclear)state.SetBit(kINoNuclearCorrection);
  double m=t->HitNucMass(),q2=utils::kinematics::XYtoQ2(energy,m,x,y),w=utils::kinematics::XYtoW(energy,m,x,y);if(!std::isfinite(m)||m<=0||!std::isfinite(q2)||!std::isfinite(w))throw std::runtime_error("Nonfinite derived hit mass/Q2/W");state.KinePtr()->Setx(x);state.KinePtr()->Sety(y);state.KinePtr()->SetQ2(q2);state.KinePtr()->SetW(w);double value=xs->XSec(&state,kPSxyfE);sf->Calculate(&state);auto wl=state.PhaseSpace().WLim(),ql=state.PhaseSpace().Q2Lim_W();Interaction tagged(state);tagged.ExclTagPtr()->SetCharm();double charm_value=charm->XSec(&tagged,kPSxyfE);for(double v:{value,charm_value,sf->F1(),sf->F2(),sf->F3(),sf->F4(),sf->F5(),sf->F6(),wl.min,wl.max,ql.min,ql.max})if(!std::isfinite(v))throw std::runtime_error("Nonfinite native density/SF/support");
  out<<"{\"value\":"<<value<<",\"structure_functions\":["<<sf->F1()<<','<<sf->F2()<<','<<sf->F3()<<','<<sf->F4()<<','<<sf->F5()<<','<<sf->F6()<<"],\"charm_value\":"<<charm_value<<",\"hit_mass\":"<<m<<",\"q2\":"<<q2<<",\"w\":"<<w<<",\"w_lower\":"<<wl.min<<",\"w_upper\":"<<wl.max<<",\"q2_lower\":"<<ql.min<<",\"q2_upper\":"<<ql.max<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(&state)?"true":"false")<<"}\n";if(++count%20==0){out.flush();std::cout<<"Dark DIS progress "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"Dark DIS complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
