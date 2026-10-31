// Development-only independent adaptive projection of linked native XSec.
#include <algorithm>
#include <functional>
#include <vector>
#include <gsl/gsl_errno.h>
#include <gsl/gsl_integration.h>
struct AngularNativeResult {double value=0,error=0,max_inner_error=0;size_t calls=0;int failures=0;size_t panels=0;};
struct AngularNative {
 genie::Interaction *interaction;const genie::NuclearModelI *nuclear;const genie::XSecAlgorithmI *model;genie::QELEvGen_BindingMode_t binding_mode;
 double binding,energy,mi,mf,ml,el=0,ps=0,slope=0,center=0,gamma=1,parallel=0,perpendicular=0,total_energy=0,epsilon=0,low=0,high=0,kf,rtol;
 bool pauli,on_shell,above=false;TVector3 beta,beam_axis,x_axis,y_axis,nx,ny,nz;
 gsl_integration_workspace *outer,*inner;AngularNativeResult result;
 AngularNative(genie::Interaction *i,const genie::NuclearModelI *n,const genie::XSecAlgorithmI *m,genie::QELEvGen_BindingMode_t bm,double eb,bool pb,double pkf,double rel):interaction(i),nuclear(n),model(m),binding_mode(bm),binding(eb),kf(pkf),rtol(rel),pauli(pb),on_shell(bm==genie::kOnShell){
  outer=gsl_integration_workspace_alloc(1000);inner=gsl_integration_workspace_alloc(1000);
  std::unique_ptr<TLorentzVector> probe(i->InitState().GetProbeP4(genie::kRfLab));energy=probe->E();const auto&hit=i->InitState().Tgt().HitNucP4();TLorentzVector total=*probe+hit;total_energy=total.E();beta=total.BoostVector();mi=i->InitState().Tgt().HitNucMass();mf=i->RecoilNucleon()->Mass();ml=i->FSPrimLepton()->Mass();epsilon=std::sqrt(mi*mi+hit.Vect().Mag2())-hit.E();
  double s=total.Mag2();if(s<=(mf+ml)*(mf+ml))return;double root=std::sqrt(s);el=(s-mf*mf+ml*ml)/(2*root);ps=std::sqrt(std::max(0.,el*el-ml*ml));probe->Boost(-beta);slope=2*probe->E()*ps;center=2*probe->E()*el-ml*ml;
  beam_axis=probe->Vect().Unit();y_axis=beam_axis.Cross(beta);perpendicular=y_axis.Mag();parallel=beta.Dot(beam_axis);gamma=total.Gamma();if(perpendicular>0){y_axis=y_axis.Unit();x_axis=y_axis.Cross(beam_axis).Unit();}else{x_axis=TVector3(1.,0.,0.);y_axis=TVector3(0.,1.,0.);}
  TVector3 z(0.,0.,1.),rotation=z.Cross(beta).Unit();double angle=beta.Angle(z);nx=TVector3(1.,0.,0.);ny=TVector3(0.,1.,0.);nz=z;if(beta.Perp()==0&&beta.Z()<0){rotation=TVector3(0.,1.,0.);angle=genie::constants::kPi;}if(rotation.Mag()>=genie::controls::kASmallNum){nx.Rotate(angle,rotation);ny.Rotate(angle,rotation);nz.Rotate(angle,rotation);}
  auto limits=i->PhaseSpace().Q2Lim();low=limits.min;high=limits.max;above=low>0&&high>low&&slope>0;
 }
 ~AngularNative(){gsl_integration_workspace_free(outer);gsl_integration_workspace_free(inner);}
 double density(double transfer,double phi){
  double mu=(center-transfer)/slope;if(std::abs(mu)>1)return 0.;TVector3 direction=mu*beam_axis+std::sqrt(std::max(0.,1-mu*mu))*(std::cos(phi)*x_axis+std::sin(phi)*y_axis);double c=std::max(-1.,std::min(1.,direction.Dot(nz))),ph=std::atan2(direction.Dot(ny),direction.Dot(nx));double eb=binding;++result.calls;
  return genie::utils::ComputeFullQELPXSec(interaction,nuclear,model,c,ph,eb,binding_mode,0.,false)/slope;
 }
 std::pair<double,double> interval(double transfer){
  double mu=(center-transfer)/slope,A=gamma*(el+ps*parallel*mu),B=gamma*ps*perpendicular*std::sqrt(std::max(0.,1-mu*mu));double lower=-INFINITY,upper=INFINITY;
  if(!on_shell){upper=energy-epsilon;if(pauli)upper=std::min(upper,total_energy-std::sqrt(mf*mf+kf*kf));}
  if(epsilon>0)upper=std::min(upper,energy+(transfer-epsilon*epsilon)/(2*epsilon));else if(epsilon<0)lower=std::max(lower,energy+(transfer-epsilon*epsilon)/(2*epsilon));
  if(B==0)return A>lower&&A<upper?std::make_pair(0.,genie::constants::kPi):std::make_pair(0.,0.);
  double left=std::acos(std::max(-1.,std::min(1.,(upper-A)/B))),right=std::acos(std::max(-1.,std::min(1.,(lower-A)/B)));return left<right?std::make_pair(left,right):std::make_pair(0.,0.);
 }
 static double callback(double x,void *p){return (*static_cast<std::function<double(double)>*>(p))(x);}
 double azimuth(double transfer){
  auto range=interval(transfer);if(range.second<=range.first)return 0.;std::function<double(double)> fn=[&](double phi){return density(transfer,phi);};gsl_function f{callback,&fn};double value=0,error=0;int status=gsl_integration_qag(&f,range.first,range.second,0.,rtol*.1,1000,GSL_INTEG_GAUSS41,inner,&value,&error);if(status)++result.failures;result.max_inner_error=std::max(result.max_inner_error,error);return 2*value;
 }
 AngularNativeResult integrate(){
  if(!above)return result;const double a0=gamma*(el+ps*parallel*center/slope),a1=-gamma*ps*parallel/slope,bscale=std::pow(gamma*ps*perpendicular,2);double b2=-bscale/(slope*slope),b1=2*bscale*center/(slope*slope),b0=bscale*(1-center*center/(slope*slope));
  std::vector<std::array<double,3>> c{{1.,0.,0.},{1.,0.,0.},{2*epsilon*(energy-a0)-epsilon*epsilon,1-2*epsilon*a1,-2*epsilon}};if(!on_shell)c[0]={energy-epsilon-a0,-a1,-1.};if(!on_shell&&pauli)c[1]={total_energy-std::sqrt(mf*mf+kf*kf)-a0,-a1,-1.};std::vector<double> edges{low,high};
  auto add=[&](double root){if(std::isfinite(root)&&root>low&&root<high)edges.push_back(root);};auto roots=[&](double A,double B,double C){if(A==0){if(B!=0)add(-C/B);return;}double d=B*B-4*A*C;if(d<0)return;double t=-.5*(B+std::copysign(std::sqrt(d),B));add(t/A);add(t!=0?C/t:-B/(2*A));};
  for(auto v:c)roots(v[1]*v[1]-v[2]*v[2]*b2,2*v[0]*v[1]-v[2]*v[2]*b1,v[0]*v[0]-v[2]*v[2]*b0);
  for(size_t i=0;i<c.size();++i)for(size_t j=i+1;j<c.size();++j)roots(0.,c[i][1]*c[j][2]-c[j][1]*c[i][2],c[i][0]*c[j][2]-c[j][0]*c[i][2]);
  std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());result.panels=edges.size()-1;
  for(size_t i=1;i<edges.size();++i){std::function<double(double)> fn=[&](double transfer){return azimuth(transfer);};gsl_function f{callback,&fn};double value=0,error=0;int status=gsl_integration_qag(&f,edges[i-1],edges[i],0.,rtol,1000,GSL_INTEG_GAUSS41,outer,&value,&error);if(status)++result.failures;result.value+=value;result.error+=error;}
  return result;
 }
};
