// Actual fresh-cache-disabled RESXSec Integral and independent child numerical diagnostics.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include "Math/IntegratorMultiDim.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Utils/XSecSplineList.h"
#include "Physics/Resonance/XSection/ReinSehgalRESXSecWithCacheFast.h"
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="RESXSec")throw std::runtime_error("usage: res_linear_integrals RESXSec INPUT OUTPUT [consumer:key=value ...]");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::set<std::string> own={"RES-Zeta","RES-Omega","RES-Ma","RES-Mv","Wcut","RES-CC-XSecScale","RES-NC-XSecScale","CKM-Vud"};
 const std::set<std::string> extra={"GVCAL-Cv3","GVCAL-Cv4","GVCAL-Cv51","GVCAL-Cv52","RES-CA50"};
 const std::set<std::string> widths={"MaxNWidthForN0Res","MaxNWidthForN2Res","MaxNWidthForGNRes"};
 auto*pool=AlgConfigPool::Instance();auto*rr=pool->FindRegistry("genie::ReinSehgalRESPXSec","NoPauliBlock");auto*br=pool->FindRegistry("genie::BergerSehgalRESPXSec2014","NoPauliBlock");auto*parent=pool->FindRegistry("genie::XSecLinearCombinations","RESXSec");auto*common=pool->CommonList("Param","Tunable");
 auto*numeric=pool->FindRegistry("genie::ReinSehgalRESXSecFast","NoPauliBlock");
 if(!rr||!br||!parent||!common||!numeric)throw std::runtime_error("Missing actual named registry");
 auto put=[](Registry*r,const std::string&key,double value){r->UnLock();r->InhibitItemLocks();r->Set(key,value);r->RestoreItemLocks();r->Lock();};
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto colon=arg.find(':'),eq=arg.find('=');if(colon==std::string::npos||eq==std::string::npos||colon>=eq)throw std::runtime_error("Expected consumer:key=value");std::string side=arg.substr(0,colon),key=arg.substr(colon+1,eq-colon-1),text=arg.substr(eq+1);size_t consumed=0;double value=std::stod(text,&consumed);if(consumed!=text.size()||!std::isfinite(value))throw std::runtime_error("Invalid finite override");
  if(side=="integrator"&&key=="gsl-relative-tolerance"&&value>0&&value<1)put(numeric,key,value);
  else if(side=="integrator"&&key=="gsl-max-eval"&&value>=100&&value<=10000000&&std::floor(value)==value){numeric->UnLock();numeric->InhibitItemLocks();numeric->Set(key,int(value));numeric->RestoreItemLocks();numeric->Lock();}
  else if(side=="shared"&&widths.count(key)){put(rr,key,value);put(br,key,value);}
  else if(side=="helicity"&&key=="WeinbergAngle")put(common,key,value);
  else if(side=="rs"&&own.count(key))put(rr,key,value);
  else if(side=="brs"&&(own.count(key)||extra.count(key)))put(br,key,value);
  else if(side=="parent"&&(key=="LinearCoefficients-0"||key=="LinearCoefficients-1"))put(parent,key,value);
  else if(side=="parent"&&key=="Normalise"&&(value==0||value==1)){parent->UnLock();parent->InhibitItemLocks();parent->Set(key,bool(value));parent->RestoreItemLocks();parent->Lock();}
  else throw std::runtime_error("Unsupported consumer/key or discrete value");
 }
 const auto*model=AlgFactory::Instance()->GetAlgorithm("genie::XSecLinearCombinations","RESXSec");const auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);if(!xs)throw std::runtime_error("Missing native parent");
 const auto*rs=dynamic_cast<const XSecAlgorithmI*>(model->SubAlg("CrossSection-0"));const auto*bs=dynamic_cast<const XSecAlgorithmI*>(model->SubAlg("CrossSection-1"));if(!rs||!bs||rs->Id().Name()!="genie::ReinSehgalRESPXSec"||bs->Id().Name()!="genie::BergerSehgalRESPXSec2014"||rs->Id().Config()!="NoPauliBlock"||bs->Id().Config()!="NoPauliBlock")throw std::runtime_error("Unexpected native child bindings");
 const auto*rs_integrator=rs->SubAlg("XSec-Integrator");const auto*brs_integrator=bs->SubAlg("XSec-Integrator");
 if(rs_integrator!=brs_integrator||rs_integrator->Id().Name()!="genie::ReinSehgalRESXSecFast"||rs_integrator->Id().Config()!="NoPauliBlock")throw std::runtime_error("Expected actual shared fresh RES integrator");
 const auto&nr=rs_integrator->GetConfig();
 if(nr.GetString("gsl-integration-type")!="adaptive"||nr.GetBool("UsePauliBlockingForRES")||RunOpt::Instance()->BareXSecPreCalc()||!XSecSplineList::Instance()->IsEmpty())throw std::runtime_error("Only explicit fresh adaptive free integral profile supported");
 const double tolerance=nr.GetDouble("gsl-relative-tolerance");const int cap=nr.GetInt("gsl-max-eval");
 if(!std::isfinite(tolerance)||tolerance<=0||tolerance>=1||cap<100||cap>10000000)throw std::runtime_error("Bounded numerical settings required");
 auto width_value=[](const Algorithm*model,const std::string&key){const auto&r=model->GetConfig();return r.Exists(key)?r.GetDouble(key):(key=="MaxNWidthForN0Res"?6.:key=="MaxNWidthForN2Res"?2.:4.);};
 for(const auto&key:widths)if(width_value(rs,key)!=width_value(bs,key))throw std::runtime_error("Unequal widths outside explicit shared BWNorm-cache profile");
 const char* names[]={"P33(1232)","S11(1535)","D13(1520)","S11(1650)","D13(1700)","D15(1675)","S31(1620)","D33(1700)","P11(1440)","P33(1600)","P13(1720)","F15(1680)","P31(1910)","P33(1920)","F35(1905)","F37(1950)","P11(1710)","F17(1970)"};
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(model->Id().Name())<<",\"config\":"<<quote(model->Id().Config())<<",\"registry\":";registry(out,model->GetConfig());out<<",\"integrator_registry\":";registry(out,nr);out<<",\"integrator_identity\":\"genie::ReinSehgalRESXSecFast/NoPauliBlock\",\"shared_integrator_pointer\":true,\"bare_cache_enabled\":false,\"external_splines_empty\":true,\"rs_registry\":";registry(out,rs->GetConfig());out<<",\"brs_registry\":";registry(out,bs->GetConfig());out<<",\"helicity_proton_registry\":";registry(out,AlgFactory::Instance()->GetAlgorithm("genie::RSHelicityAmplModelNCp","Default")->GetConfig());out<<",\"helicity_neutron_registry\":";registry(out,AlgFactory::Instance()->GetAlgorithm("genie::RSHelicityAmplModelNCn","Default")->GetConfig());
 out<<",\"effective_shared_widths\":{";bool first_width=true;for(const auto&key:widths){if(!first_width)out<<',';first_width=false;out<<quote(key)<<':'<<width_value(rs,key);}out<<"},\"normalization_profile\":\"equal-width fresh-process BWNorm cache; header primes identical child normalization\",\"resonances\":[";
 const auto&r=rs->GetConfig();const double n0=r.Exists("MaxNWidthForN0Res")?r.GetDouble("MaxNWidthForN0Res"):6.,n2=r.Exists("MaxNWidthForN2Res")?r.GetDouble("MaxNWidthForN2Res"):2.,ng=r.Exists("MaxNWidthForGNRes")?r.GetDouble("MaxNWidthForGNRes"):4.;
 for(int i=0;i<18;++i){if(i)out<<',';auto res=utils::res::FromString(names[i]);out<<"{\"name\":"<<quote(names[i])<<",\"mass\":"<<utils::res::Mass(res)<<",\"width\":"<<utils::res::Width(res)<<",\"norm\":"<<utils::res::BWNorm(res,n0,n2,ng)<<'}';}
 out<<"],\"pdg_masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"constants\":{\"fermi_constant\":"<<constants::kGF<<",\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"photon_test\":"<<constants::kPhotontest<<"},\"resolved_xml\":{";
 first=true;for(auto name:{"CommonParam.xml","XSecLinearCombinations.xml","BergerSehgalRESPXSec2014.xml","ReinSehgalRESPXSec.xml","ReinSehgalRESXSecFast.xml","RSHelicityAmplModelCC.xml","RSHelicityAmplModelNCp.xml","RSHelicityAmplModelNCn.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int res,current,hit,probe,total;double energy,w,q2;size_t count=0;
 while(in>>res>>current>>hit>>probe>>energy>>w>>q2>>total){
  if(total!=1||(hit!=2212&&hit!=2112)||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||res<0||res>17||current<0||current>1||!std::isfinite(energy)||energy<=0||!std::isfinite(w)||w<=0||!std::isfinite(q2)||q2<0)throw std::runtime_error("Invalid row");
  const int target=hit==2212?1000010010:1000000010;
  std::unique_ptr<Interaction> state(current?Interaction::RESNC(target,hit,probe,energy):Interaction::RESCC(target,hit,probe,energy));state->SetBit(kIAssumeFreeNucleon);state->ExclTagPtr()->SetResonance(utils::res::FromString(names[res]));state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q2);
  double value=xs->Integral(state.get());double child0=rs->Integral(state.get()),child1=bs->Integral(state.get());if(!std::isfinite(value)||!std::isfinite(child0)||!std::isfinite(child1))throw std::runtime_error("Nonfinite native total");
  struct Diagnostic{double value=0,error=0;int status=0;unsigned evaluations=0;};
  auto diagnose=[&](const XSecAlgorithmI*child){Diagnostic d;if(!child->ValidProcess(state.get())||!state->PhaseSpace().IsAboveThreshold())return d;
   utils::gsl::d2XSecRESFast_dWQ2_E function(child,state.get());ROOT::Math::IntegratorMultiDim ig(ROOT::Math::IntegrationMultiDim::kADAPTIVE,0,tolerance,cap);ig.SetFunction(function);double lower[2]={0,0},upper[2]={1,1};const double unit=1E-38*units::cm2;
   d.value=ig.Integral(lower,upper)*unit;d.error=ig.Error()*unit;d.status=ig.Status();d.evaluations=ig.GetIntegrator()->NEval();
   if(!std::isfinite(d.value)||!std::isfinite(d.error)||d.error<0)throw std::runtime_error("Nonfinite adaptive diagnostic");return d;};
  const auto d0=diagnose(rs),d1=diagnose(bs);
  const auto wl=state->PhaseSpace().WLim(),ql=state->PhaseSpace().Q2Lim_W();
  out<<"{\"value\":"<<value<<",\"children\":["<<child0<<','<<child1<<"],\"diagnostics\":[";
  bool fd=true;for(const auto&d:{d0,d1}){if(!fd)out<<',';fd=false;out<<"{\"value\":"<<d.value<<",\"error\":"<<d.error<<",\"status\":"<<d.status<<",\"evaluations\":"<<d.evaluations<<",\"requested_cap\":"<<cap<<",\"relative_tolerance\":"<<tolerance<<'}';}
  out<<"],\"valid_process\":"<<(xs->ValidProcess(state.get())?"true":"false")<<",\"above_threshold\":"<<(state->PhaseSpace().IsAboveThreshold()?"true":"false")<<",\"W_bounds\":["<<wl.min<<','<<wl.max<<"],\"threshold\":"<<state->PhaseSpace().Threshold()<<"}\n";
  if(++count%1000==0){out.flush();std::cout<<"Native RES composition progress "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"Native RES composition complete "<<count<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
