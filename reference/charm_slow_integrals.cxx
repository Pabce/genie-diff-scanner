// Independent native adaptive W/logQ2 finite-bin projection of slow charm.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <Math/IntegratorMultiDim.h>
#include <Math/Functor.h>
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
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: charm_slow CHARM INPUT OUTPUT [consumer:KEY=VALUE]");
 std::string model=argv[1];if(model!="CHARM")throw std::runtime_error("Unsupported model");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 std::string sf_name="BYStrucFunc";
 for(int i=4;i<argc;++i){std::string arg=argv[i];if(arg=="top:SFAlg=QPMDISStrucFunc")sf_name="QPMDISStrucFunc";}
 std::map<std::string,Registry*> regs={{"top",pool->FindRegistry("genie::QPMDISPXSec","Default")},{"sf",pool->FindRegistry("genie::"+sf_name,"Default")},{"pdf",pool->FindRegistry("genie::BYPDF","Default")},{"charm",pool->FindRegistry("genie::SlowRsclCharmDISPXSecLO","CC-Default")}};
 const std::map<std::string,std::set<std::string>> numeric={
 {"top",{"DIS-CC-XSecScale","DIS-NC-XSecScale","DIS-EM-XSecScale","WeinbergAngle"}},
 {"sf",{"CKM-Vcd","CKM-Vcs","CKM-Vud","CKM-Vus","Charm-Mass","PDF-Q2min","LowQ2CutoffF1F2","WeinbergAngle","BY-A","BY-B","BY-CsU","BY-CsD","BY-Cv1U","BY-Cv2U","BY-Cv1D","BY-Cv2D"}},
 {"pdf",{"BY-X0","BY-X1","BY-X2","PDF-Q2min"}},{"charm",{"Charm-Mass","CKM-Vcd","CKM-Vcs"}}};
 const std::set<std::string> booleans={"IncludeR","IncludeNuclMod","Use2016Corrections","Charm-Prod-Off"};
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find(':'),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+1,eq-c-1),v=s.substr(eq+1);if(consumer!="charm"&&consumer!="pdf")throw std::runtime_error("Only charm/pdf override consumers are active");auto*reg=regs.at(consumer);reg->UnLock();reg->InhibitItemLocks();
  if(consumer=="sf"&&booleans.count(key)){if(v!="True"&&v!="False")throw std::runtime_error("Boolean required");reg->Set(key,v=="True");}
  else if((consumer=="sf"||consumer=="charm")&&key=="PDF-Set"){if(v!="BYPDF"&&v!="GRV98LO")throw std::runtime_error("Unsupported PDF");reg->Set(key,RgAlg("genie::"+v,"Default"));}
  else if(consumer=="top"&&key=="SFAlg"){if(v!="BYStrucFunc"&&v!="QPMDISStrucFunc")throw std::runtime_error("Unsupported SF");reg->Set(key,RgAlg("genie::"+v,"Default"));}
  else{if(!numeric.at(consumer).count(key))throw std::runtime_error("Unknown key");double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");reg->Set(key,value);}
  reg->RestoreItemLocks();reg->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm(model=="QPM"?"genie::QPMDISPXSec":"genie::SlowRsclCharmDISPXSecLO",model=="QPM"?"Default":"CC-Default");
 auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing XSec model");
 auto*charm=model=="CHARM"?alg:alg->SubAlg("CharmXSec");auto*cpdf=charm->SubAlg("PDF-Set");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("Input/output unavailable");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());
 auto emit=[&](const std::string&label,const Algorithm*a){out<<",\""<<label<<"_algorithm\":"<<quote(a->Id().Name())<<",\""<<label<<"_registry\":";registry(out,a->GetConfig());};
 emit("charm",charm);emit("charm_pdf",cpdf);emit("charm_base_pdf",cpdf->Id().Name()=="genie::BYPDF"?cpdf->SubAlg("Uncorr-PDF-Set"):cpdf);
 if(model=="QPM"){auto*sf=alg->SubAlg("SFAlg");auto*pdf=sf->SubAlg("PDF-Set");emit("sf",sf);emit("pdf",pdf);emit("base_pdf",pdf->Id().Name()=="genie::BYPDF"?pdf->SubAlg("Uncorr-PDF-Set"):pdf);}
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"alpha\":"<<constants::kAem<<",\"w_mass\":"<<constants::kMw<<",\"z_mass\":"<<constants::kMz<<"},\"phase_constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"lightest_charm_hadron_mass\":"<<constants::kLightestChmHad<<",\"small_number\":"<<controls::kASmallNum<<",\"photon_test\":"<<constants::kPhotontest<<"},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","QPMDISPXSec.xml","SlowRsclCharmDISPXSecLO.xml","BYStrucFunc.xml","QPMDISStrucFunc.xml","BYPDF.xml","GRV98LO.xml","DISXSec.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int target,hit,probe,current,cap;double energy,wlo,whi,qlo,qhi,mass,tolerance;size_t n=0;
 while(in>>target>>hit>>probe>>current>>energy>>wlo>>whi>>qlo>>qhi>>mass>>tolerance>>cap){
  for(double v:{energy,wlo,whi,qlo,qhi,mass,tolerance})if(!std::isfinite(v))throw std::runtime_error("Nonfinite input");
  if((current!=1&&current!=2)||energy<=0||mass<=0||wlo<=0||whi<wlo||qlo<=0||qhi<qlo||tolerance<=0||cap<100)throw std::runtime_error("Invalid finite-bin row");
  std::unique_ptr<Interaction> state(current==1?Interaction::DISCC(target,hit,probe,energy):Interaction::DISNC(target,hit,probe,energy));
  state->InitStatePtr()->TgtPtr()->SetHitNucP4(TLorentzVector(0,0,0,mass));state->ExclTagPtr()->SetCharm();
  int evaluations=0,status=0;double value=0,error=0;
  if(whi>wlo&&qhi>qlo){
   ROOT::Math::Functor fun([&](const double*coord){
    if(++evaluations>cap)throw std::runtime_error("Explicit finite-bin evaluation cap exceeded");
    double w=coord[0],q=std::exp(coord[1]),den=w*w-mass*mass+q;
    if(!std::isfinite(den)||den<=0)throw std::runtime_error("Invalid derived xy denominator");
    double x=q/den,y=den/(2*mass*energy),jac=w*q/(mass*energy*den);
    if(!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(jac))throw std::runtime_error("Nonfinite derived xy geometry");
    state->KinePtr()->Setx(x);state->KinePtr()->Sety(y);state->KinePtr()->SetQ2(q);state->KinePtr()->SetW(w);
    double v=xs->XSec(state.get(),kPSxyfE)*jac*1e12;
    if(!std::isfinite(v))throw std::runtime_error("Nonfinite scaled native integrand");return v;
   },2);
   ROOT::Math::IntegratorMultiDim ig(fun,ROOT::Math::IntegrationMultiDim::kADAPTIVE,1e-18,tolerance,cap);
   double lower[]={wlo,std::log(qlo)},upper[]={whi,std::log(qhi)};
   double integral=ig.Integral(lower,upper),estimate=ig.Error();
   if(!std::isfinite(integral)||!std::isfinite(estimate)||estimate<0)throw std::runtime_error("Invalid native adaptive output");
   value=integral/1e12;error=estimate/1e12;status=ig.Status();
  }
  out<<"{\"value\":"<<value<<",\"estimated_error\":"<<error<<",\"status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"lepton_mass\":"<<state->FSPrimLepton()->Mass()<<",\"threshold\":"<<state->PhaseSpace().Threshold()<<",\"valid_process\":"<<(xs->ValidProcess(state.get())?"true":"false")<<"}\n";
  out.flush();std::cout<<"Slow charm adaptive progress "<<++n<<" evaluations "<<evaluations<<" status "<<status<<'\n'<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Native DIS/charm complete "<<n<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
