// Development-only KNO-tuned DIS composition oracle; uncached ordinary factory.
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
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/DeepInelastic/XSection/KNOTunedQPMDISPXSec.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
struct JoinAccess {
 using type=double (KNOTunedQPMDISPXSec::*)(const Interaction*) const;
 friend type private_method(JoinAccess);
};
template<typename Tag,typename Tag::type Method> struct PrivateMethod {
 friend typename Tag::type private_method(Tag){return Method;}
};
template struct PrivateMethod<JoinAccess,&KNOTunedQPMDISPXSec::DISRESJoinSuppressionFactor>;
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: kno_dis KNO INPUT OUTPUT [consumer:KEY=VALUE]");
 std::string model=argv[1];if(model!="KNO")throw std::runtime_error("Unsupported model");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 std::string sf_name="BYStrucFunc";
 for(int i=4;i<argc;++i){std::string arg=argv[i];if(arg=="top:SFAlg=QPMDISStrucFunc")sf_name="QPMDISStrucFunc";}
 std::map<std::string,Registry*> regs={{"top",pool->FindRegistry("genie::QPMDISPXSec","Default")},{"sf",pool->FindRegistry("genie::"+sf_name,"Default")},{"pdf",pool->FindRegistry("genie::BYPDF","Default")},{"charm",pool->FindRegistry("genie::AivazisCharmPXSecLO","CC-Default")}};
 std::map<std::string,std::set<std::string>> numeric={
 {"top",{"DIS-CC-XSecScale","DIS-NC-XSecScale","DIS-EM-XSecScale","WeinbergAngle"}},
 {"sf",{"CKM-Vcd","CKM-Vcs","CKM-Vud","CKM-Vus","Charm-Mass","PDF-Q2min","LowQ2CutoffF1F2","WeinbergAngle","BY-A","BY-B","BY-CsU","BY-CsD","BY-Cv1U","BY-Cv2U","BY-Cv1D","BY-Cv2D"}},
 {"pdf",{"BY-X0","BY-X1","BY-X2","PDF-Q2min"}},{"charm",{"Charm-Mass","CKM-Vcd","CKM-Vcs"}}};
 regs["join"]=pool->FindRegistry("genie::KNOTunedQPMDISPXSec","Default");
 regs["had"]=pool->FindRegistry("genie::AGKYLowW2019","Default");
 numeric["join"]={"Wcut","NRB-EM-XSecScale"};numeric["had"]={"Wcut"};
 for(auto sp:{"vp","vn","vbp","vbn"}){
  for(auto name:{"Alpha","Beta","LevyC"})numeric["had"].insert(std::string("KNO-")+name+"-"+sp);
  for(auto current:{"CC","NC","EM"})for(auto n:{"2","3"})numeric["had"].insert(std::string("DIS-HMultWgt-")+sp+"-"+current+"-m"+n);
 }
 for(const auto&item:regs)if(!item.second)throw std::runtime_error("Missing registry: "+item.first);
 const std::set<std::string> booleans={"IncludeR","IncludeNuclMod","Use2016Corrections","Charm-Prod-Off"};
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find(':'),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+1,eq-c-1),v=s.substr(eq+1);if(!regs.count(consumer))throw std::runtime_error("Unknown consumer");auto*reg=regs.at(consumer);reg->UnLock();reg->InhibitItemLocks();
  if(consumer=="sf"&&booleans.count(key)){if(v!="True"&&v!="False")throw std::runtime_error("Boolean required");reg->Set(key,v=="True");}
  else if((consumer=="sf"||consumer=="charm")&&key=="PDF-Set"){if(v!="BYPDF"&&v!="GRV98LO")throw std::runtime_error("Unsupported PDF");reg->Set(key,RgAlg("genie::"+v,"Default"));}
  else if(consumer=="top"&&key=="SFAlg"){if(v!="BYStrucFunc"&&v!="QPMDISStrucFunc")throw std::runtime_error("Unsupported SF");reg->Set(key,RgAlg("genie::"+v,"Default"));}
  else{if(!numeric.at(consumer).count(key))throw std::runtime_error("Unknown key");double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");reg->Set(key,value);}
  reg->RestoreItemLocks();reg->Lock();
 }
 auto*parent=AlgFactory::Instance()->GetAlgorithm("genie::KNOTunedQPMDISPXSec","Default");
 auto*xs=dynamic_cast<const KNOTunedQPMDISPXSec*>(parent);if(!xs)throw std::runtime_error("Missing KNO model");
 auto*alg=parent->SubAlg("DISModel");
 auto*bare=dynamic_cast<const XSecAlgorithmI*>(alg);if(!bare)throw std::runtime_error("Missing QPM model");
 auto*charm=alg->SubAlg("CharmXSec");auto*cpdf=charm->SubAlg("PDF-Set");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("Input/output unavailable");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());
 auto emit=[&](const std::string&label,const Algorithm*a){out<<",\""<<label<<"_algorithm\":"<<quote(a->Id().Name())<<",\""<<label<<"_registry\":";registry(out,a->GetConfig());};
 emit("join",parent);emit("hadronizer",parent->SubAlg("Hadronizer"));
 emit("integrator",parent->SubAlg("XSec-Integrator"));emit("charm",charm);emit("charm_pdf",cpdf);emit("charm_base_pdf",cpdf->Id().Name()=="genie::BYPDF"?cpdf->SubAlg("Uncorr-PDF-Set"):cpdf);
 {auto*sf=alg->SubAlg("SFAlg");auto*pdf=sf->SubAlg("PDF-Set");emit("sf",sf);emit("pdf",pdf);emit("base_pdf",pdf->Id().Name()=="genie::BYPDF"?pdf->SubAlg("Uncorr-PDF-Set"):pdf);}
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"alpha\":"<<constants::kAem<<",\"w_mass\":"<<constants::kMw<<",\"z_mass\":"<<constants::kMz<<"},\"phase_constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"lightest_charm_hadron_mass\":"<<constants::kLightestChmHad<<",\"small_number\":"<<controls::kASmallNum<<",\"photon_test\":"<<constants::kPhotontest<<"},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","KNOTunedQPMDISPXSec.xml","AGKYLowW2019.xml","QPMDISPXSec.xml","AivazisCharmPXSecLO.xml","BYStrucFunc.xml","QPMDISStrucFunc.xml","BYPDF.xml","GRV98LO.xml","DISXSec.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"adapter_profile\":\"uncached_KNO; explicit_input_skip_process_and_no_nuclear_bits; no_total\",\"bare_xsec_precalc\":false}\n";
 int target,hit,probe,current,quark,sea,assume,nonuc,skip_process,do_total;double energy,x,y,mass;size_t n=0;
 while(in>>target>>hit>>probe>>current>>energy>>x>>y>>quark>>sea>>assume>>nonuc>>mass>>skip_process>>do_total){
  if(do_total||current<0||current>2)throw std::runtime_error("Invalid row or unsupported native total");
  std::unique_ptr<Interaction> state(current==0?Interaction::DISEM(target,hit,probe,energy):current==1?Interaction::DISCC(target,hit,probe,energy):Interaction::DISNC(target,hit,probe,energy));
  auto*tgt=state->InitStatePtr()->TgtPtr();tgt->SetHitNucP4(TLorentzVector(0,0,0,mass));if(quark){tgt->SetHitQrkPdg(quark);tgt->SetHitSeaQrk(sea!=0);}
  if(skip_process)state->SetBit(kISkipProcessChk);if(assume)state->SetBit(kIAssumeFreeNucleon);if(nonuc)state->SetBit(kINoNuclearCorrection);
  double q2=2*mass*energy*x*y,w=std::sqrt(std::max(0.,mass*mass+2*mass*energy*y*(1-x)));
  state->KinePtr()->Setx(x);state->KinePtr()->Sety(y);state->KinePtr()->SetQ2(q2);state->KinePtr()->SetW(w);
  auto wl=state->PhaseSpace().WLim(),ql=state->PhaseSpace().Q2Lim_W();
  bool process=xs->ValidProcess(state.get()),kin=xs->ValidKinematics(state.get());
  double value=xs->XSec(state.get(),kPSxyfE);
  double bare_value=bare->XSec(state.get(),kPSxyfE);
  double factor=(xs->*private_method(JoinAccess{}))(state.get());
  out<<"{\"bare_value\":"<<bare_value<<",\"join_factor\":"<<factor<<',';
  auto child=dynamic_cast<const XSecAlgorithmI*>(charm);Interaction tagged(*state);tagged.ExclTagPtr()->SetCharm();
  if(skip_process)tagged.SetBit(kISkipProcessChk);if(assume)tagged.SetBit(kIAssumeFreeNucleon);if(nonuc)tagged.SetBit(kINoNuclearCorrection);
  double charm_value=child->XSec(&tagged,kPSxyfE);
  double total=0.;
  out<<"\"skip_process\":"<<(skip_process?"true":"false")<<",\"no_nuclear_correction\":"<<(nonuc?"true":"false")<<",\"charm_value\":"<<charm_value<<",\"charm_valid_process\":"<<(child->ValidProcess(&tagged)?"true":"false")<<",\"total_requested\":"<<(do_total?"true":"false")<<",\"total\":"<<total<<',';
  out<<"\"value\":"<<value<<",\"valid_process\":"<<(process?"true":"false")<<",\"valid_kinematics\":"<<(kin?"true":"false")<<",\"lepton_mass\":"<<state->FSPrimLepton()->Mass()<<",\"threshold\":"<<state->PhaseSpace().Threshold()<<",\"w\":"<<w<<",\"q2\":"<<q2<<",\"phase\":["<<wl.min<<','<<wl.max<<','<<ql.min<<','<<ql.max<<"],\"em_q2_min\":"<<state->PhaseSpace().GetQ2MinEM()<<"}\n";
  if(++n%1000==0){out.flush();std::cout<<"Native KNO progress "<<n<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");out.flush();if(!out)throw std::runtime_error("Flush failed");std::cout<<"Native KNO complete "<<n<<" rows\n"<<std::flush;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n'<<std::flush;std::_Exit(2);}
