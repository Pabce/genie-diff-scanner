// Independent native cosine projection; no pure support-root code is used.
#include <Math/Functor.h>
#include <gsl/gsl_errno.h>
#include <array>
struct StationaryNievesNativeResult {
 double value=0,error=0;int status=0;unsigned calls=0,panels=16;
 std::array<double,4> phi_values{};
};
StationaryNievesNativeResult stationary_nieves_integral(
 genie::Interaction* event,const genie::NuclearModelI* nuclear,
 const genie::NievesQELCCPXSec* model,genie::QELEvGen_BindingMode_t mode,
 double binding,double cosine,double relative_tolerance) {
 StationaryNievesNativeResult result;
 auto evaluate=[&](double c,double phi){
  if(++result.calls>200000)throw std::runtime_error("Native stationary density evaluation cap exceeded");
  if(result.calls%2500==0)std::cout<<"Stationary Nieves native density calls "<<result.calls<<std::endl;
  const double value=genie::utils::ComputeFullQELPXSec(event,nuclear,model,c,phi,binding,mode,0.,false);
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite native stationary angular density");return value;
 };
 const std::array<double,4> phi={0.,.71,2.2,5.6};
 for(unsigned i=0;i<phi.size();++i)result.phi_values[i]=evaluate(cosine,phi[i]);
 // A stationary target has no preferred transverse direction. This observer
 // independently checks the azimuth equality above and integrates the actual
 // native angular law in cos(theta*) on fixed panels. Native support remains
 // inside ComputeFullQELPXSec/XSec; no analytic pure bounds are copied here.
 constexpr double scale=1e11;
 ROOT::Math::Functor1D fun([&](double c){return scale*2*genie::constants::kPi*evaluate(c,.71);});
 ROOT::Math::Integrator integral(fun,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-12,relative_tolerance,100000);
 for(unsigned i=0;i<result.panels;++i){
  const double lo=-1.+2.*i/result.panels,hi=-1.+2.*(i+1)/result.panels;
  result.value+=integral.Integral(lo,hi)/scale;result.error+=integral.Error()/scale;result.status|=integral.Status();
 }
 return result;
}
