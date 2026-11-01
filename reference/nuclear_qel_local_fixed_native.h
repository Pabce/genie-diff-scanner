// Development-only fixed Gaussian projection of the SAME linked native point
// kernel as the sealed adaptive oracle. Independent linear-Q2 cubic map and
// ordinary linear-phi Gaussian rule; no numerical acceptance is implied here.
#define AngularNative AngularAdaptiveBase
#include "nuclear_qel_angular_native.h"
#undef AngularNative
int fixed_angular_q_order=32,fixed_angular_phi_order=16;
struct AngularNative:AngularAdaptiveBase {
 using AngularAdaptiveBase::AngularAdaptiveBase;
 static gsl_integration_glfixed_table *rule(int order){
  static std::map<int,gsl_integration_glfixed_table*> rules;
  if(!rules.count(order))rules[order]=gsl_integration_glfixed_table_alloc(order);
  if(!rules[order])throw std::runtime_error("Native fixed angular rule allocation failed");
  return rules[order];
 }
 double fixed_azimuth(double transfer){
  auto range=interval(transfer);if(range.second<=range.first)return 0.;double sum=0.;
  for(int i=0;i<fixed_angular_phi_order;++i){double phi,weight;gsl_integration_glfixed_point(range.first,range.second,i,&phi,&weight,rule(fixed_angular_phi_order));sum+=weight*density(transfer,phi);}
  return 2*sum;
 }
 AngularNativeResult integrate(){
  if(!above)return result;
  const double a0=gamma*(el+ps*parallel*center/slope),a1=-gamma*ps*parallel/slope,bscale=std::pow(gamma*ps*perpendicular,2);
  double b2=-bscale/(slope*slope),b1=2*bscale*center/(slope*slope),b0=bscale*(1-center*center/(slope*slope));
  std::vector<std::array<double,3>> c{{1.,0.,0.},{1.,0.,0.},{2*epsilon*(energy-a0)-epsilon*epsilon,1-2*epsilon*a1,-2*epsilon}};
  if(!on_shell)c[0]={energy-epsilon-a0,-a1,-1.};
  if(!on_shell&&pauli)c[1]={total_energy-std::sqrt(mf*mf+kf*kf)-a0,-a1,-1.};
  std::vector<double> edges{low,high};auto add=[&](double root){if(std::isfinite(root)&&root>low&&root<high)edges.push_back(root);};
  auto roots=[&](double A,double B,double C){if(A==0){if(B!=0)add(-C/B);return;}double d=B*B-4*A*C;if(d<0)return;double t=-.5*(B+std::copysign(std::sqrt(d),B));add(t/A);add(t!=0?C/t:-B/(2*A));};
  for(auto v:c)roots(v[1]*v[1]-v[2]*v[2]*b2,2*v[0]*v[1]-v[2]*v[2]*b1,v[0]*v[0]-v[2]*v[2]*b0);
  for(size_t i=0;i<c.size();++i)for(size_t j=i+1;j<c.size();++j)roots(0.,c[i][1]*c[j][2]-c[j][1]*c[i][2],c[i][0]*c[j][2]-c[j][0]*c[i][2]);
  std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());result.panels=edges.size()-1;
  for(size_t i=1;i<edges.size();++i){double width=edges[i]-edges[i-1];
   for(int j=0;j<fixed_angular_q_order;++j){double u,weight;gsl_integration_glfixed_point(0.,1.,j,&u,&weight,rule(fixed_angular_q_order));
    double transfer=edges[i-1]+width*u*u*(3-2*u),jacobian=width*6*u*(1-u);result.value+=weight*jacobian*fixed_azimuth(transfer);
   }
  }
  if(!std::isfinite(result.value))++result.failures;
  // Fixed-rule errors are unavailable. The caller emits JSON null, never a
  // fictitious zero error; independent rule refinement provides acceptance.
  result.error=std::numeric_limits<double>::quiet_NaN();return result;
 }
};
