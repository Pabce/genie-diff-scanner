// Independent stationary projection of the unchanged linked native density.
// At exactly zero spatial momentum the lepton energy is affine in physical
// Q2. Use its unsquared cut equations; squared equations lose a double root
// when their discriminant rounds negative. No native source/ABI is modified.
#define AngularNative AngularStationaryBase
#include "nuclear_qel_angular_native.h"
#undef AngularNative
int fixed_angular_q_order=64,fixed_angular_phi_order=16;
struct AngularNative:AngularStationaryBase {
 using AngularStationaryBase::AngularStationaryBase;
 static gsl_integration_glfixed_table *rule(int order){
  static std::map<int,gsl_integration_glfixed_table*> rules;
  if(!rules.count(order))rules[order]=gsl_integration_glfixed_table_alloc(order);
  if(!rules[order])throw std::runtime_error("Stationary Gaussian allocation failed");
  return rules[order];
 }
 double fixed_azimuth(double transfer){
  auto range=interval(transfer);if(range.second<=range.first)return 0.;double sum=0.;
  for(int i=0;i<fixed_angular_phi_order;++i){double phi,weight;
   gsl_integration_glfixed_point(range.first,range.second,i,&phi,&weight,rule(fixed_angular_phi_order));
   sum+=weight*density(transfer,phi);
  }
  return 2*sum;
 }
 AngularNativeResult integrate(){
  if(interaction->InitState().Tgt().HitNucP4().Vect().Mag2()!=0.)
   throw std::runtime_error("Stationary projection requires zero physical momentum");
  if(!above)return result;
  if(perpendicular!=0.)throw std::runtime_error("Unexpected transverse stationary boost");
  const double a0=gamma*(el+ps*parallel*center/slope),a1=-gamma*ps*parallel/slope;
  std::vector<std::pair<double,double>> cuts{{2*epsilon*(energy-a0)-epsilon*epsilon,1-2*epsilon*a1}};
  if(!on_shell)cuts.emplace_back(energy-epsilon-a0,-a1);
  if(!on_shell&&pauli)cuts.emplace_back(total_energy-std::sqrt(mf*mf+kf*kf)-a0,-a1);
  std::vector<double> edges{low,high};
  for(auto [offset,coefficient]:cuts)if(coefficient!=0.){
   const double root=-offset/coefficient;
   if(std::isfinite(root)&&root>low&&root<high)edges.push_back(root);
  }
  std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
  result.panels=edges.size()-1;
  for(size_t panel=1;panel<edges.size();++panel){
   const double width=edges[panel]-edges[panel-1];
   for(int j=0;j<fixed_angular_q_order;++j){double u,weight;
    gsl_integration_glfixed_point(0.,1.,j,&u,&weight,rule(fixed_angular_q_order));
    const double transfer=edges[panel-1]+width*u*u*(3-2*u),jacobian=width*6*u*(1-u);
    result.value+=weight*jacobian*fixed_azimuth(transfer);
   }
  }
  if(!std::isfinite(result.value))++result.failures;
  result.error=std::numeric_limits<double>::quiet_NaN();return result;
 }
};
