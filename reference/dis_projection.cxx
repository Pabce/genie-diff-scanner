// Compact development-only native density under the same explicit input flags.
// Source/state setup mirrors dis_total_contract; no diagnostic child or totals.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/RefFrame.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
std::pair<double,double> projected(double E,double x,double y,double M,double ml,double mi){
 const double ep=E*(1-y),q2=2*M*E*x*y;
 const double pi=std::sqrt(E*E-mi*mi),pf=std::sqrt(ep*ep-ml*ml);
 return {ep,(2*E*ep-q2-mi*mi-ml*ml)/(2*pi*pf)};
}
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: dis_projection QPM|CHARM INPUT OUTPUT [consumer:KEY=VALUE]");
 std::string model=argv[1];if(model!="QPM"&&model!="CHARM")throw std::runtime_error("Unsupported model");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 std::string sf_name="BYStrucFunc";
 for(int i=4;i<argc;++i){std::string arg=argv[i];if(arg=="top:SFAlg=QPMDISStrucFunc")sf_name="QPMDISStrucFunc";}
 std::map<std::string,Registry*> regs={{"top",pool->FindRegistry("genie::QPMDISPXSec","Default")},{"sf",pool->FindRegistry("genie::"+sf_name,"Default")},{"pdf",pool->FindRegistry("genie::BYPDF","Default")},{"charm",pool->FindRegistry("genie::AivazisCharmPXSecLO","CC-Default")}};
 const std::map<std::string,std::set<std::string>> numeric={
 {"top",{"DIS-CC-XSecScale","DIS-NC-XSecScale","DIS-EM-XSecScale","WeinbergAngle"}},
 {"sf",{"CKM-Vcd","CKM-Vcs","CKM-Vud","CKM-Vus","Charm-Mass","PDF-Q2min","LowQ2CutoffF1F2","WeinbergAngle","BY-A","BY-B","BY-CsU","BY-CsD","BY-Cv1U","BY-Cv2U","BY-Cv1D","BY-Cv2D"}},
 {"pdf",{"BY-X0","BY-X1","BY-X2","PDF-Q2min"}},{"charm",{"Charm-Mass","CKM-Vcd","CKM-Vcs"}}};
 const std::set<std::string> booleans={"IncludeR","IncludeNuclMod","Use2016Corrections","Charm-Prod-Off"};
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find(':'),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+1,eq-c-1),v=s.substr(eq+1);if(!regs.count(consumer))throw std::runtime_error("Unknown consumer");auto*reg=regs.at(consumer);reg->UnLock();reg->InhibitItemLocks();
  if(consumer=="sf"&&booleans.count(key)){if(v!="True"&&v!="False")throw std::runtime_error("Boolean required");reg->Set(key,v=="True");}
  else if((consumer=="sf"||consumer=="charm")&&key=="PDF-Set"){if(v!="BYPDF"&&v!="GRV98LO")throw std::runtime_error("Unsupported PDF");reg->Set(key,RgAlg("genie::"+v,"Default"));}
  else if(consumer=="top"&&key=="SFAlg"){if(v!="BYStrucFunc"&&v!="QPMDISStrucFunc")throw std::runtime_error("Unsupported SF");reg->Set(key,RgAlg("genie::"+v,"Default"));}
  else{if(!numeric.at(consumer).count(key))throw std::runtime_error("Unknown key");double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");reg->Set(key,value);}
  reg->RestoreItemLocks();reg->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm(model=="QPM"?"genie::QPMDISPXSec":"genie::AivazisCharmPXSecLO",model=="QPM"?"Default":"CC-Default");
 auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing XSec model");
 auto*charm=model=="CHARM"?alg:alg->SubAlg("CharmXSec");auto*cpdf=charm->SubAlg("PDF-Set");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("Input/output unavailable");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());
 auto emit=[&](const std::string&label,const Algorithm*a){out<<",\""<<label<<"_algorithm\":"<<quote(a->Id().Name())<<",\""<<label<<"_registry\":";registry(out,a->GetConfig());};
 emit("integrator",alg->SubAlg("XSec-Integrator"));emit("charm",charm);emit("charm_pdf",cpdf);emit("charm_base_pdf",cpdf->Id().Name()=="genie::BYPDF"?cpdf->SubAlg("Uncorr-PDF-Set"):cpdf);
 if(model=="QPM"){auto*sf=alg->SubAlg("SFAlg");auto*pdf=sf->SubAlg("PDF-Set");emit("sf",sf);emit("pdf",pdf);emit("base_pdf",pdf->Id().Name()=="genie::BYPDF"?pdf->SubAlg("Uncorr-PDF-Set"):pdf);}
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"alpha\":"<<constants::kAem<<",\"w_mass\":"<<constants::kMw<<",\"z_mass\":"<<constants::kMz<<"},\"phase_constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"lightest_charm_hadron_mass\":"<<constants::kLightestChmHad<<",\"small_number\":"<<controls::kASmallNum<<",\"photon_test\":"<<constants::kPhotontest<<"},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","QPMDISPXSec.xml","AivazisCharmPXSecLO.xml","BYStrucFunc.xml","QPMDISStrucFunc.xml","BYPDF.xml","GRV98LO.xml","DISXSec.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"adapter_profile\":\"explicit_input_skip_process_bit_and_no_nuclear_correction_bit; stationary_hit_outgoing_projection_native_WQ2_chain\",\"bare_xsec_precalc\":false}\n";
 int target,hit,probe,current,quark,sea,assume,nonuc,skip_process,do_total;double energy,x,y,mass;size_t n=0;
 while(in>>target>>hit>>probe>>current>>energy>>x>>y>>quark>>sea>>assume>>nonuc>>mass>>skip_process>>do_total){
  if(do_total!=0)throw std::runtime_error("Density batch rejects requested totals");
  std::unique_ptr<Interaction> state(current==0?Interaction::DISEM(target,hit,probe,energy):current==1?Interaction::DISCC(target,hit,probe,energy):Interaction::DISNC(target,hit,probe,energy));
  auto*tgt=state->InitStatePtr()->TgtPtr();tgt->SetHitNucP4(TLorentzVector(0,0,0,mass));if(quark){tgt->SetHitQrkPdg(quark);tgt->SetHitSeaQrk(sea!=0);}
  if(skip_process)state->SetBit(kISkipProcessChk);if(assume)state->SetBit(kIAssumeFreeNucleon);if(nonuc)state->SetBit(kINoNuclearCorrection);if(model=="CHARM")state->ExclTagPtr()->SetCharm();
  double q2=2*mass*energy*x*y,w=std::sqrt(std::max(0.,mass*mass+2*mass*energy*y*(1-x)));
  state->KinePtr()->Setx(x);state->KinePtr()->Sety(y);state->KinePtr()->SetQ2(q2);state->KinePtr()->SetW(w);
  const double value=xs->XSec(state.get(),kPSxyfE);
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite native density");
  const double ml=state->FSPrimLepton()->Mass(),mi=state->InitState().Probe()->Mass();
  const auto point=projected(energy,x,y,mass,ml,mi);
  const double pi=std::sqrt(energy*energy-mi*mi),pf=std::sqrt(point.first*point.first-ml*ml);
  TLorentzVector k(0,0,pi,energy),kp(pf*std::sqrt(std::max(0.,1-point.second*point.second)),0,pf*point.second,point.first);
  const double jw=utils::kinematics::Jacobian(state.get(),kPSWQ2fE,kPSTlctl);
  const double jxy=utils::kinematics::Jacobian(state.get(),kPSxyfE,kPSWQ2fE)*jw;
  const double vout=xs->XSec(state.get(),kPSWQ2fE)*jw;
  const double h=1e-6;
  auto xp=projected(energy,x+h,y,mass,ml,mi),xm=projected(energy,x-h,y,mass,ml,mi);
  auto yp=projected(energy,x,y+h,mass,ml,mi),ym=projected(energy,x,y-h,mass,ml,mi);
  const double det=((xp.first-xm.first)*(yp.second-ym.second)-(yp.first-ym.first)*(xp.second-xm.second))/(4*h*h);
  out<<"{\"value\":"<<value<<",\"projected_value\":"<<vout<<",\"projected_energy\":"<<point.first
   <<",\"projected_cosine\":"<<point.second<<",\"incident_mass\":"<<mi<<",\"lepton_mass\":"<<ml
   <<",\"jacobian\":"<<jxy<<",\"jacobian_fd\":"<<1/std::abs(det)<<",\"q2_fourvector\":"<<-(k-kp).M2()<<"}\n";
  if(++n%10000==0){out.flush();std::cout<<"Compact native DIS/charm progress "<<n<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Compact native DIS/charm complete "<<n<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
