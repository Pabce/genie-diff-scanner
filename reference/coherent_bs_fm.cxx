// Direct Berger-Sehgal 2015 coherent-pion oracle. GENIE source is read-only.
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
 if(argc<4||std::string(argv[1])!="BergerSehgalFM"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_bs_fm BergerSehgalFM INPUT NEW_OUTPUT [consumer::KEY=VALUE]");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find("::"),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");
  auto consumer=s.substr(0,c),key=s.substr(c+2,eq-c-2),v=s.substr(eq+1);Registry*r=nullptr;
  if(consumer=="model"&&std::set<std::string>{"COH-Ma","COH-Ro","CabibboAngle","COH-UseRSPionXSec"}.count(key))r=pool->FindRegistry("genie::BergerSehgalFMCOHPiPXSec2015","Default");
  else if(consumer=="integrator"&&std::set<std::string>{"gsl-integration-type","gsl-relative-tolerance","gsl-max-eval","gsl-min-eval","COH-Q2-min","COH-Q2-max","COH-t-max"}.count(key))r=pool->FindRegistry("genie::COHXSec","Default");
  else throw std::runtime_error("Unsupported override");
  r->UnLock();r->InhibitItemLocks();
  if(key=="gsl-integration-type")r->Set(key,v);
  else if(key=="COH-UseRSPionXSec"){if(v!="0"&&v!="1")throw std::runtime_error("Boolean must be 0/1");r->Set(key,v=="1");}
  else if(key=="gsl-max-eval"||key=="gsl-min-eval")r->Set(key,std::stoi(v));
  else{double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");r->Set(key,value);}
  r->RestoreItemLocks();r->Lock();
 }
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::BergerSehgalFMCOHPiPXSec2015","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing BergerSehgalFM model");
 auto*integrator=alg->SubAlg("XSec-Integrator");if(integrator->Id().Name()!="genie::COHXSec")throw std::runtime_error("Unexpected integrator");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,integrator->GetConfig());
 out<<",\"constants\":{\"gf\":"<<constants::kGF<<",\"proton_mass\":"<<constants::kProtonMass<<",\"nucleon_mass\":"<<constants::kNucleonMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"fermi\":"<<units::fermi<<",\"millibarn\":"<<units::mb<<",\"epsilon\":"<<controls::kASmallNum<<"},\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","BergerSehgalFMCOHPiPXSec2015.xml","COHXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int target,probe,cc,mode;double e,q2,y,t;size_t count=0;
 while(in>>target>>probe>>cc>>e>>q2>>y>>t>>mode){
  if(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)throw std::runtime_error("Neutrino probe required");if(cc!=0&&cc!=1)throw std::runtime_error("CC selector 0/1");
  int pion=cc?(probe>0?211:-211):111;
  std::unique_ptr<Interaction>s(cc?Interaction::COHCC(target,probe,pion,e):Interaction::COHNC(target,probe,pion,e));s->KinePtr()->SetQ2(q2);s->KinePtr()->Sety(y);s->KinePtr()->Sett(t);utils::kinematics::UpdateXFromQ2Y(s.get());
  double value;if(mode==0)value=xs->XSec(s.get(),kPSQ2yfE);else if(mode==1)value=xs->Integral(s.get());else throw std::runtime_error("Mode 0 density or 1 native integral");
  const auto&phase=s->PhaseSpace();auto xl=phase.Limits(kKVx),yl=phase.Limits(kKVy);
  out<<"{\"value\":";number(out,value);out<<",\"target_mass\":"<<PDGLibrary::Instance()->Find(target)->Mass()<<",\"lepton_mass\":"<<s->FSPrimLepton()->Mass()<<",\"threshold\":"<<phase.Threshold()<<",\"x_lower\":"<<xl.min<<",\"x_upper\":"<<xl.max<<",\"y_lower\":"<<yl.min<<",\"y_upper\":"<<yl.max<<",\"mode\":"<<mode<<"}\n";
  if(++count%20000==0){out.flush();std::cout<<"BS FM coherent progress "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"BS FM coherent complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
