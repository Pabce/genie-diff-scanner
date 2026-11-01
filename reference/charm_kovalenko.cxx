// Development observer: actual Kovalenko density and its actual PDF integrand.
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <memory>
#include <Math/Functor.h>
#include <Math/Integrator.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/Charm/XSection/KovalenkoQELCharmPXSec.h"
#include "Physics/PartonDistributions/PDF.h"
#include "Physics/PartonDistributions/PDFModelI.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("charm_kovalenko GRV98LO|BYPDF INPUT NEW_OUTPUT [consumer:KEY=VALUE]");
 std::string profile=argv[1];if(profile!="GRV98LO"&&profile!="BYPDF")throw std::runtime_error("Explicit PDF profile required");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();auto*reg=pool->FindRegistry("genie::KovalenkoQELCharmPXSec","Default");auto*pdfreg=pool->FindRegistry("genie::BYPDF","Default");if(!reg||!pdfreg)throw std::runtime_error("Missing registry");
 const std::map<std::string,double> defaults={{"Scale-LambdaP",.8*.0102},{"Scale-SigmaP",.8*.0028},{"Scale-SigmaPP",.8*.0159},{"Res-DeltaM-Lambda",.56},{"Res-DeltaM-Sigma",.20},{"Mo",std::sqrt(.1)}};
 // Optional source defaults are explicitly installed for consumer readback.
 reg->UnLock();reg->InhibitItemLocks();for(const auto&item:defaults)reg->Set(item.first,item.second);reg->Set("PDF-Set",RgAlg("genie::"+profile,"Default"));reg->RestoreItemLocks();reg->Lock();
 const std::set<std::string> pdfkeys={"BY-X0","BY-X1","BY-X2","PDF-Q2min"};
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find(':'),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Malformed override");auto consumer=s.substr(0,c),key=s.substr(c+1,eq-c-1);double v=std::stod(s.substr(eq+1));if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");Registry*r=nullptr;if(consumer=="charm"&&defaults.count(key))r=reg;else if(consumer=="pdf"&&pdfkeys.count(key)&&profile=="BYPDF")r=pdfreg;else throw std::runtime_error("Unknown/inactive override");r->UnLock();r->InhibitItemLocks();r->Set(key,v);r->RestoreItemLocks();r->Lock();}
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::KovalenkoQELCharmPXSec","Default");auto*xs=dynamic_cast<const XSecAlgorithmI*>(alg);auto*pdf=dynamic_cast<const PDFModelI*>(alg->SubAlg("PDF-Set"));if(!xs||!pdf||alg->Id().Name()!="genie::KovalenkoQELCharmPXSec"||alg->Id().Config()!="Default"||pdf->Id().Name()!="genie::"+profile||pdf->Id().Config()!="Default")throw std::runtime_error("Resolved provider mismatch");auto*base=profile=="BYPDF"?pdf->SubAlg("Uncorr-PDF-Set"):pdf;if(base->Id().Name()!="genie::GRV98LO"||base->Id().Config()!="Default")throw std::runtime_error("Unresolved base PDF");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"configuration\":"<<quote(alg->Id().Config())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"pdf_algorithm\":"<<quote(pdf->Id().Name())<<",\"pdf_config\":"<<quote(pdf->Id().Config())<<",\"pdf_registry\":";registry(out,pdf->GetConfig());out<<",\"base_pdf_registry\":";registry(out,base->GetConfig());out<<",\"gf\":"<<constants::kGF<<",\"source_optional_defaults_explicit\":true,\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","master_config.xml","ModelConfiguration.xml","KovalenkoQELCharmPXSec.xml","BYPDF.xml","GRV98LO.xml","QELXSec.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,hit,probe,current,charm,free;double e,q;size_t n=0;
 while(in>>target>>hit>>probe>>current>>charm>>e>>q>>free){
  if((hit!=2212&&hit!=2112)||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||(current!=0&&current!=1)||(charm!=4122&&charm!=4212&&charm!=4222)||!std::isfinite(e)||e<=0||!std::isfinite(q)||q<=0||(free!=0&&free!=1))throw std::runtime_error("Invalid state");
  std::unique_ptr<Interaction>s(current==0?Interaction::QELCC(target,hit,probe,e):Interaction::QELNC(target,hit,probe,e));s->ExclTagPtr()->SetCharm(charm);s->KinePtr()->SetQ2(q);if(free)s->SetBit(kIAssumeFreeNucleon);
  const double m=s->InitState().Tgt().HitNucMass(),mr=PDGLibrary::Instance()->Find(charm)->Mass(),delta=alg->GetConfig().GetDouble(charm==4122?"Res-DeltaM-Lambda":"Res-DeltaM-Sigma"),mo=alg->GetConfig().GetDouble("Mo"),vplus=((mr+delta)*(mr+delta)-m*m+q)/(2*m),lower=(q/m)/(vplus+std::sqrt(vplus*vplus+q))*(1+(1+mo*mo/(q+mo*mo))*mo*mo/q);
  PDF values;values.SetModel(pdf);utils::gsl::wrap::KovQELCharmIntegrand actual(&values,q,hit);int calls=0;
  ROOT::Math::Functor1D counted([&](double x){if(++calls>100000)throw std::runtime_error("Diagnostic evaluation cap");double f=actual(x);if(!std::isfinite(f))throw std::runtime_error("Nonfinite PDF integrand");return f;});ROOT::Math::Integrator integral(counted,ROOT::Math::IntegrationOneDim::kADAPTIVE,1.,1e-4,100000);double dr=integral.Integral(lower,.999),error=integral.Error();int status=integral.Status();double value=xs->XSec(s.get(),kPSQ2fE);if(!std::isfinite(value)||!std::isfinite(lower)||!std::isfinite(dr)||!std::isfinite(error)||error<0)throw std::runtime_error("Nonfinite result");
  out<<"{\"value\":"<<value<<",\"pdf_integral\":"<<dr<<",\"pdf_error\":"<<error<<",\"pdf_status\":"<<status<<",\"pdf_evaluations\":"<<calls<<",\"lower_xi\":"<<lower<<",\"valid_process\":"<<(xs->ValidProcess(s.get())?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(s.get())?"true":"false")<<",\"hit_mass\":"<<m<<",\"resonance_mass\":"<<mr<<",\"lepton_mass\":"<<s->FSPrimLepton()->Mass()<<",\"target_A\":"<<s->InitState().Tgt().A()<<",\"target_Z\":"<<s->InitState().Tgt().Z()<<"}\n";
  if(++n%100==0){out.flush();std::cout<<"Kovalenko rows "<<n<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");std::cout<<"Kovalenko completed "<<n<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
