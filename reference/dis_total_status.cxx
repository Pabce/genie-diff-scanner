// Development-only fresh DIS totals with explicit numerical reference profiles.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <Math/IntegratorMultiDim.h>
#include "Framework/Conventions/Units.h"
#include "Framework/Numerical/GSLUtils.h"
#include "Physics/XSectionIntegration/GSLXSecFunc.h"
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/RefFrame.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XSecSplineList.h"
#include "Physics/XSectionIntegration/XSecIntegratorI.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
class ScaledDensity final:public XSecAlgorithmI {
 const XSecAlgorithmI* model_;double scale_;
public:
 ScaledDensity(const XSecAlgorithmI*m,double scale):XSecAlgorithmI("audited::ScaledDISDensity"),model_(m),scale_(scale){}
 double XSec(const Interaction*i,KinePhaseSpace_t k)const override{return scale_*model_->XSec(i,k);}
 double Integral(const Interaction*)const override{throw std::runtime_error("ScaledDensity has no implicit integrator");}
 bool ValidProcess(const Interaction*i)const override{return model_->ValidProcess(i);}
 bool ValidKinematics(const Interaction*i)const override{return model_->ValidKinematics(i);}
};
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: dis_total_status QPM|CHARM INPUT OUTPUT [consumer:KEY=VALUE]");
 std::string model=argv[1];if(model!="QPM"&&model!="CHARM")throw std::runtime_error("Unsupported model");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 if(!XSecSplineList::Instance()->IsEmpty())throw std::runtime_error("Fresh-total profile requires an empty spline list");
 auto*pool=AlgConfigPool::Instance();
 std::string sf_name="BYStrucFunc";
 for(int i=4;i<argc;++i){std::string arg=argv[i];if(arg=="top:SFAlg=QPMDISStrucFunc")sf_name="QPMDISStrucFunc";}
 std::map<std::string,Registry*> regs={{"integrator",pool->FindRegistry("genie::DISXSec","Default")},{"top",pool->FindRegistry("genie::QPMDISPXSec","Default")},{"sf",pool->FindRegistry("genie::"+sf_name,"Default")},{"pdf",pool->FindRegistry("genie::BYPDF","Default")},{"charm",pool->FindRegistry("genie::AivazisCharmPXSecLO","CC-Default")}};
 const std::map<std::string,std::set<std::string>> numeric={
 {"integrator",{"gsl-relative-tolerance"}},{"top",{"DIS-CC-XSecScale","DIS-NC-XSecScale","DIS-EM-XSecScale","WeinbergAngle"}},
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
 out<<"],\"adapter_profile\":\"explicit_input_skip_process_bit_and_no_nuclear_correction_bit; observed_fresh_DISXSec_setup_with_status_and_explicit_numerical_scale\",\"empty_spline_list\":true,\"bare_xsec_precalc\":false}\n";
 int target,hit,probe,current,quark,sea,assume,nonuc,skip_process,do_total;double energy,x,y,mass;size_t n=0;
 while(in>>target>>hit>>probe>>current>>energy>>x>>y>>quark>>sea>>assume>>nonuc>>mass>>skip_process>>do_total){
  std::unique_ptr<Interaction> state(current==0?Interaction::DISEM(target,hit,probe,energy):current==1?Interaction::DISCC(target,hit,probe,energy):Interaction::DISNC(target,hit,probe,energy));
  auto*tgt=state->InitStatePtr()->TgtPtr();tgt->SetHitNucP4(TLorentzVector(0,0,0,mass));if(quark){tgt->SetHitQrkPdg(quark);tgt->SetHitSeaQrk(sea!=0);}
  if(skip_process)state->SetBit(kISkipProcessChk);if(assume)state->SetBit(kIAssumeFreeNucleon);if(nonuc)state->SetBit(kINoNuclearCorrection);if(model=="CHARM")state->ExclTagPtr()->SetCharm();
  double q2=2*mass*energy*x*y,w=std::sqrt(std::max(0.,mass*mass+2*mass*energy*y*(1-x)));
  state->KinePtr()->Setx(x);state->KinePtr()->Sety(y);state->KinePtr()->SetQ2(q2);state->KinePtr()->SetW(w);
  auto wl=state->PhaseSpace().WLim(),ql=state->PhaseSpace().Q2Lim_W();
  bool process=xs->ValidProcess(state.get()),kin=xs->ValidKinematics(state.get());
  double value=xs->XSec(state.get(),kPSxyfE);
  auto child=dynamic_cast<const XSecAlgorithmI*>(charm);Interaction tagged(*state);tagged.ExclTagPtr()->SetCharm();
  if(skip_process)tagged.SetBit(kISkipProcessChk);if(assume)tagged.SetBit(kIAssumeFreeNucleon);if(nonuc)tagged.SetBit(kINoNuclearCorrection);
  double charm_value=child->XSec(&tagged,kPSxyfE);
  if(do_total<0||do_total>3)throw std::runtime_error("Total mode must be0,1(default),2(scale1e6),3(scale1e9)");
  double integration_scale=do_total==2?1.e6:do_total==3?1.e9:1.;
  double total=0.,absolute_error=0.;int integration_status=-1,neval=0;
  if(do_total){
   // Independent observer of the exact fresh DISXSec integration setup.
   Interaction integration_state(*state);integration_state.SetBit(kISkipProcessChk);integration_state.SetBit(kINoNuclearCorrection);
   auto wr=state->PhaseSpace().WLim(),qr=state->PhaseSpace().Q2Lim();
   ScaledDensity scaled(xs,integration_scale);
   utils::gsl::d2XSec_dWdQ2_E func(&scaled,&integration_state);
   const Registry& settings=alg->SubAlg("XSec-Integrator")->GetConfig();
   auto kind=utils::gsl::IntegrationNDimTypeFromString(settings.GetString("gsl-integration-type"));
   ROOT::Math::IntegratorMultiDim ig(func,kind,1.,settings.GetDouble("gsl-relative-tolerance"),settings.GetInt("gsl-max-eval"));
   double lower[2]={wr.min,qr.min},upper[2]={wr.max,qr.max};
   total=ig.Integral(lower,upper)*(1.e-38*units::cm2)/integration_scale;
   absolute_error=ig.Error()*(1.e-38*units::cm2)/integration_scale;integration_status=ig.Status();neval=ig.GetIntegrator()->NEval();
  }
  out<<"{\"integration_status\":"<<integration_status<<",\"absolute_error\":"<<absolute_error<<",\"evaluations\":"<<neval<<',';
  out<<"\"integration_scale\":"<<integration_scale<<',';
  out<<"\"skip_process\":"<<(skip_process?"true":"false")<<",\"no_nuclear_correction\":"<<(nonuc?"true":"false")<<",\"charm_value\":"<<charm_value<<",\"charm_valid_process\":"<<(child->ValidProcess(&tagged)?"true":"false")<<",\"total_requested\":"<<(do_total?"true":"false")<<",\"total\":"<<total<<',';
  out<<"\"value\":"<<value<<",\"valid_process\":"<<(process?"true":"false")<<",\"valid_kinematics\":"<<(kin?"true":"false")<<",\"lepton_mass\":"<<state->FSPrimLepton()->Mass()<<",\"threshold\":"<<state->PhaseSpace().Threshold()<<",\"w\":"<<w<<",\"q2\":"<<q2<<",\"phase\":["<<wl.min<<','<<wl.max<<','<<ql.min<<','<<ql.max<<"],\"em_q2_min\":"<<state->PhaseSpace().GetQ2MinEM()<<"}\n";
  if(++n%1000==0){out.flush();std::cout<<"Native DIS/charm progress "<<n<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Native DIS/charm complete "<<n<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
