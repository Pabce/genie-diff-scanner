// Development-only access to the linked native vcr method. No source/layout
// mutation, and no copied Coulomb density formula in this observer.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <complex>
#include <Math/Integrator.h>
#include <Math/IFunction.h>
#include "catalogue_json.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Target.h"
#include "Framework/Conventions/Constants.h"
#include "Physics/QuasiElastic/XSection/QELFormFactors.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/NuclearState/PauliBlocker.h"
#include "Physics/QuasiElastic/XSection/QELUtils.h"
#include "Physics/Common/QvalueShifter.h"
#define private public
#include "Physics/QuasiElastic/XSection/NievesQELCCPXSec.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc!=6)throw std::runtime_error("nuclear_coulomb INPUT OUTPUT MODE R0 SCALE");
 if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 const std::string mode=argv[3];const double r0=std::stod(argv[4]),scale=std::stod(argv[5]);
 if((mode!="VertexGenerator"&&mode!="Nieves")||!std::isfinite(r0)||r0<=0||!std::isfinite(scale))throw std::runtime_error("Invalid profile");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::NievesQELCCPXSec","Dipole");
 Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("RmaxMode",mode);cfg.Set("NUCL-R0",r0);cfg.Set("CoulombScale",scale);cfg.RestoreItemLocks();cfg.Lock();
 NievesQELCCPXSec model;model.Configure(cfg);
 if(model.fR0!=r0||model.fCoulombScale!=scale||model.fCoulombRmaxMode!=(mode=="Nieves"?kMatchNieves:kMatchVertexGeneratorRmax))throw std::runtime_error("Resolved profile mismatch");
 std::ifstream in(argv[1]);std::ofstream out(argv[2]);out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::NievesQELCCPXSec/Dipole\",\"registry\":";registry(out,model.GetConfig());
 out<<",\"resolved_r0\":"<<model.fR0<<",\"resolved_scale\":"<<model.fCoulombScale<<",\"resolved_mode\":"<<quote(mode)<<",\"alpha\":"<<constants::kAem<<",\"hbarc\":"<<model.fhbarc<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int a,z,count=0;double radius;
 while(in>>a>>z>>radius){
  if(a<2||z<1||z>a||!std::isfinite(radius)||radius<0)throw std::runtime_error("Invalid nuclear input");
  Target target(z,a);const double upper=mode=="Nieves"?(a>20?std::pow(a,.35)+9.25*.54:std::sqrt(20.)*1.75):3*r0*std::pow(a,1./3.);
  const double current=std::min(radius,upper),prefactor=-constants::kAem*4*constants::kPi*model.fhbarc*scale;
  utils::gsl::wrap::NievesQELvcrIntegrand integrand(current,a,z);
  out<<"{\"a\":"<<a<<",\"z\":"<<z<<",\"radius\":"<<radius<<",\"rmax\":"<<upper<<",\"native_vcr\":"<<model.vcr(&target,radius)<<",\"split_projection\":[";
  for(int irule=0;irule<2;++irule){
   ROOT::Math::Integrator ig(integrand,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-14,irule?1e-12:1e-10,100000);
   double value=0,error=0;int status=0;
   if(current>0){value+=ig.Integral(0,current);error+=ig.Error();status|=ig.Status();}
   if(current<upper){value+=ig.Integral(current,upper);error+=ig.Error();status|=ig.Status();}
   if(irule)out<<',';out<<"{\"value\":"<<prefactor*value<<",\"error\":"<<std::abs(prefactor)*error<<",\"status\":"<<status<<"}";
  }
  out<<"],\"integrand_checks\":[";bool first=true;for(double r:{0.,upper*.17,upper*.61,upper}){if(!first)out<<',';first=false;out<<'['<<r<<','<<integrand(r)<<']';}
  out<<"]}\n";out.flush();std::cout<<"Coulomb native case "<<++count<<" A="<<a<<" r="<<radius<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");out.flush();std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
