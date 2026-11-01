// Free-proton Rein diffraction: fresh and explicitly preupdated native states.
#include <cmath>
#include <fstream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Utils/HadXSUtils.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream&o,double x){if(std::isfinite(x))o<<x;else o<<"null";}
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="ReinDFR"||std::ifstream(argv[3]).good())throw std::runtime_error("diffractive_rein ReinDFR INPUT NEW_OUTPUT [consumer::KEY=VALUE]");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("DFR");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find("::"),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+2,eq-c-2),v=s.substr(eq+1);Registry*r=nullptr;
  if(consumer=="model"&&std::set<std::string>{"DFR-Ma","DFR-Beta"}.count(key))r=pool->FindRegistry("genie::ReinDFRPXSec","Default");
  else if(consumer=="phase"&&key=="DFR-t-max")r=pool->CommonList("Param","Diffractive");
  else if(consumer=="integrator"&&std::set<std::string>{"DFR-t-max","gsl-integration-type","gsl-relative-tolerance","gsl-max-eval","gsl-min-eval"}.count(key))r=pool->FindRegistry("genie::DFRXSec","Default");
  else throw std::runtime_error("Unsupported override");
  r->UnLock();r->InhibitItemLocks();
  if(key=="gsl-integration-type")r->Set(key,v);
  else if(key=="gsl-max-eval"||key=="gsl-min-eval")r->Set(key,std::stoi(v));
  else{double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");r->Set(key,value);}
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::ReinDFRPXSec","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing ReinDFR model");
 auto*integrator=alg->SubAlg("XSec-Integrator");if(integrator->Id().Name()!="genie::DFRXSec")throw std::runtime_error("Unexpected integrator");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,integrator->GetConfig());
 out<<",\"phase_registry\":";registry(out,*pool->CommonList("Param","Diffractive"));
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"proton_mass\":"<<PDGLibrary::Instance()->Find(2212)->Mass()<<",\"pion_mass\":"<<constants::kPionMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"millibarn\":"<<units::mb<<"},\"phase_constants\":{\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"lightest_charm_hadron_mass\":"<<constants::kLightestChmHad<<",\"small_number\":"<<controls::kASmallNum<<",\"photon_test\":"<<constants::kPhotontest<<",\"weak_q2_min\":"<<controls::kMinQ2Limit<<",\"em_q2_min\":0.02},\"table\":{\"log10_min\":"<<utils::hadxs::kInelMinLog10P<<",\"log10_step\":"<<utils::hadxs::kIneldLog10P<<",\"low_momentum_scale\":0.1059,\"total\":[";
 for(int i=0;i<60;++i){if(i)out<<',';out<<utils::hadxs::kTotSig[i];}out<<"]},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","ReinDFRPXSec.xml","DFRXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int probe,cc,mode;double e,x,y,t;size_t count=0;
 while(in>>probe>>cc>>e>>x>>y>>t>>mode){
  if(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)throw std::runtime_error("Neutrino probe required");if(cc!=0&&cc!=1)throw std::runtime_error("CC selector 0/1");
  std::unique_ptr<Interaction>s(Interaction::DFRCC(1000010010,2212,probe,e));
  if(!cc)s->SetProcInfo(ProcessInfo(kScDiffractive,kIntWeakNC));
  s->KinePtr()->Setx(x);s->KinePtr()->Sety(y);s->KinePtr()->Sett(t);
  if(mode==1)utils::kinematics::UpdateWQ2FromXY(s.get());else if(mode!=0)throw std::runtime_error("Mode0 fresh or1 explicitly preupdated current state");
  double value=xs->XSec(s.get(),kPSxytfE);const auto&phase=s->PhaseSpace();auto wl=phase.WLim(),ql=phase.Q2Lim_W();
  out<<"{\"value\":";number(out,value);out<<",\"mass\":"<<s->InitState().Tgt().HitNucMass()<<",\"lepton_mass\":"<<s->FSPrimLepton()->Mass()<<",\"threshold\":"<<phase.Threshold()<<",\"w\":";number(out,s->Kine().W());out<<",\"q2\":";number(out,s->Kine().Q2());
  out<<",\"w_lower\":"<<wl.min<<",\"w_upper\":"<<wl.max<<",\"q2_lower\":"<<ql.min<<",\"q2_upper\":"<<ql.max<<",\"phase_t_upper\":"<<KPhaseSpace::GetTMaxDFR()<<",\"mode\":"<<mode<<"}\n";
  if(++count%20000==0){out.flush();std::cout<<"Rein DFR current-state progress "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Rein DFR complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
