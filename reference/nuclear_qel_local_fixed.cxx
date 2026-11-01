// Independent fixed-radius LocalFGM average of linked native angular integrals.
// Native histogram projection only; no event or nuclear random sampling.
#include <cmath>
#include <limits>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include <map>
#include <algorithm>
#include <TH1D.h>
#include <gsl/gsl_eigen.h>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Physics/NuclearState/NuclearModelI.h"
// Existing nonvirtual ProbDistro access only; no native source/layout change.
#define private public
#include "Physics/NuclearState/LocalFGM.h"
#undef private
#include "Physics/NuclearState/PauliBlocker.h"
#include "Physics/QuasiElastic/XSection/QELUtils.h"
#include "Physics/QuasiElastic/XSection/LwlynSmithQELCCPXSec.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
#include <array>
#include "nuclear_qel_local_fixed_native.h"
using Rule=std::vector<std::pair<double,double>>;
Rule legendre_rule(int n){
 Rule result;for(int i=0;i<n;++i){double z=std::cos(M_PI*(i+.75)/(n+.5)),d=0.;for(int j=0;j<40;++j){double a=1,b=0;for(int k=1;k<=n;++k){double c=b;b=a;a=((2*k-1)*z*b-(k-1)*c)/k;}d=n*(z*a-b)/(z*z-1);double next=z-a/d;if(std::abs(next-z)<2e-16){z=next;break;}z=next;}result.emplace_back((z+1)/2,1/((1-z*z)*d*d));}return result;
}
Rule gaussian_histogram(const TH1D&hist,double cap,int order,double&acceptance,double lower=0.){
 std::vector<double> points,weights;const auto inner=legendre_rule(order);double left=1e100,right=-1e100;acceptance=0.;
 for(int i=1;i<=hist.GetNbinsX();++i){double edge=hist.GetBinLowEdge(i),lo=std::max(edge,lower),hi=std::min(edge+hist.GetBinWidth(i),cap),density=hist.GetBinContent(i);if(hi<=lo||density==0)continue;if(!(density>0))throw std::runtime_error("Invalid native density");left=std::min(left,lo);right=std::max(right,hi);acceptance+=density*(hi-lo);for(auto [u,w]:inner){points.push_back(lo+(hi-lo)*u);weights.push_back(density*(hi-lo)*w);}}
 if(!(acceptance>0&&right>left))return {};
 for(size_t i=0;i<points.size();++i){points[i]=2*(points[i]-left)/(right-left)-1;weights[i]/=acceptance;}
 std::vector<double> previous(points.size(),0.),current(points.size(),1.);double beta_previous=0.;gsl_matrix *matrix=gsl_matrix_calloc(order,order),*vectors=gsl_matrix_alloc(order,order);gsl_vector *values=gsl_vector_alloc(order);auto *workspace=gsl_eigen_symmv_alloc(order);
 for(int j=0;j<order;++j){double alpha=0;for(size_t i=0;i<points.size();++i)alpha+=weights[i]*points[i]*current[i]*current[i];gsl_matrix_set(matrix,j,j,alpha);if(j==order-1)break;std::vector<double> residual(points.size());double norm=0;for(size_t i=0;i<points.size();++i){residual[i]=(points[i]-alpha)*current[i]-beta_previous*previous[i];norm+=weights[i]*residual[i]*residual[i];}double beta=std::sqrt(norm);if(!(beta>0))throw std::runtime_error("Degenerate Gaussian rule");gsl_matrix_set(matrix,j,j+1,beta);gsl_matrix_set(matrix,j+1,j,beta);previous=current;for(size_t i=0;i<points.size();++i)current[i]=residual[i]/beta;beta_previous=beta;}
 if(gsl_eigen_symmv(matrix,values,vectors,workspace))throw std::runtime_error("Gaussian eigenproblem failed");gsl_eigen_symmv_sort(values,vectors,GSL_EIGEN_SORT_VAL_ASC);Rule rule;for(int i=0;i<order;++i)rule.emplace_back(left+(gsl_vector_get(values,i)+1)*(right-left)/2,std::pow(gsl_matrix_get(vectors,0,i),2));gsl_matrix_free(matrix);gsl_matrix_free(vectors);gsl_vector_free(values);gsl_eigen_symmv_free(workspace);return rule;
}
std::vector<double> orientation_partition(double p,double eb,double mi,double mf,double ml,double energy,double recoil_energy,bool ceiling,double qmin,double high){
 std::vector<double> edges{-1.,high};auto add=[&](double x){if(std::isfinite(x)&&x>-1&&x<high)edges.push_back(x);};
 auto roots=[&](double a,double b,double c){if(a==0){if(b!=0)add(-c/b);return;}double disc=b*b-4*a*c;if(disc<0)return;double t=-.5*(b+std::copysign(std::sqrt(disc),b));add(t/a);add(t!=0?c/t:-b/(2*a));};
 const double moff2=eb*eb-p*p,moff=std::sqrt(moff2);if(qmin>0){double nu=(qmin+mf*mf-moff2)/(2*moff),required=(qmin+ml*ml)/(2*qmin)*(nu+std::sqrt(nu*nu+qmin));add((eb-moff*required/energy)/p);}
 const double lepton_energy=energy+eb-recoil_energy;
 if(ceiling&&lepton_energy>=ml&&recoil_energy>=mf){
  double lp=std::sqrt(lepton_energy*lepton_energy-ml*ml),rp=std::sqrt(recoil_energy*recoil_energy-mf*mf);add((std::pow(lp-rp,2)-energy*energy-p*p)/(2*energy*p));add((std::pow(lp+rp,2)-energy*energy-p*p)/(2*energy*p));
  double lz=lepton_energy-(ml*ml+qmin)/(2*energy),transverse2=lepton_energy*lepton_energy-ml*ml-lz*lz,s0=moff2+2*energy*eb;
  if(qmin>0&&transverse2>=0){double a=(energy+eb)*lepton_energy-(s0+ml*ml-mf*mf)/2-energy*lz,b=p*(energy-lz),c=p*p*transverse2;roots(b*b+c,2*a*b,a*a-c);}
 }
 std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());return edges;
}
void p4(std::ostream&out,const TLorentzVector&v){out<<'['<<v.Px()<<','<<v.Py()<<','<<v.Pz()<<','<<v.E()<<']';}
int main(int argc,char **argv)try{
 if(argc<7)throw std::runtime_error("nuclear_qel_local_fixed INPUT OUTPUT DO_PAULI RELTOL Q_ORDER PHI_ORDER [XML_KEY=DOUBLE ...]");if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");unsetenv("GXMLPATH");
 fixed_angular_q_order=std::stoi(argv[5]);fixed_angular_phi_order=std::stoi(argv[6]);if(fixed_angular_q_order<2||fixed_angular_phi_order<2)throw std::runtime_error("Invalid angular order");
 gsl_set_error_handler_off();const double reltol=std::stod(argv[4]);if(!(reltol>0&&reltol<.1))throw std::runtime_error("Invalid relative tolerance");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=7;i<argc;++i){std::string s=argv[i];auto eq=s.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");tunable->Set(s.substr(0,eq),std::stod(s.substr(eq+1)));}tunable->RestoreItemLocks();tunable->Lock();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::LwlynSmithQELCCPXSec","Dipole");Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("DoPauliBlocking",bool(std::stoi(argv[3])));cfg.RestoreItemLocks();cfg.Lock();LwlynSmithQELCCPXSec model;model.Configure(cfg);
 auto *nuclear=dynamic_cast<const NuclearModelI*>(model.SubAlg("IntegralNuclearModel"));auto *blocker=dynamic_cast<const PauliBlocker*>(model.SubAlg("PauliBlockerAlg"));if(!nuclear||!blocker)throw std::runtime_error("Missing nuclear services");
 std::ofstream out(argv[2]);std::ifstream in(argv[1]);out<<std::setprecision(17)<<"{\"angular_projection\":\"fixed-cubic-linear-Q2-and-linear-phi\",\"angular_q_order\":"<<fixed_angular_q_order<<",\"angular_phi_order\":"<<fixed_angular_phi_order<<",\"angular_error_available\":false,\"registry\":";registry(out,model.GetConfig());auto *ff=model.SubAlg("FormFactorsAlg");out<<",\"ff_registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());out<<",\"nuclear_registry\":";registry(out,nuclear->GetConfig());out<<",\"pauli_registry\":";registry(out,blocker->GetConfig());out<<",\"masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"gf\":"<<constants::kGF<<",\"pion_mass\":"<<constants::kPionMass<<",\"average_nucleon_mass\":"<<constants::kNucleonMass<<",\"local_hbarc\":"<<1/units::fermi<<",\"pauli_hbarc\":"<<constants::kLightSpeed*constants::kPlankConstant/units::fermi<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int probe,a,z,momdep,positive,porder,corder,only_index;double energy,radius,pmax,cutoff,src,offset;std::string mode;size_t count=0;
 while(in>>probe>>a>>z>>energy>>radius>>pmax>>cutoff>>src>>offset>>momdep>>positive>>mode>>porder>>corder>>only_index){
  if(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16)throw std::runtime_error("Unsupported probe");
  if(porder<2||corder<2||only_index>=2*porder)throw std::runtime_error("Invalid quadrature order/index");
  const int hit=probe>0?2112:2212,ion=1000000000+10000*z+10*a;
  std::unique_ptr<Interaction> interaction(Interaction::QELCC(ion,hit,probe,energy));auto *target=interaction->InitState().TgtPtr();target->SetHitNucPosition(radius);interaction->KinePtr()->SetQ2(0.);
  Registry ncfg(nuclear->GetConfig());ncfg.UnLock();ncfg.InhibitItemLocks();
  ncfg.Set("LFG-MomentumMax",pmax);ncfg.Set("LFG-MomentumCutOff",cutoff);ncfg.Set("SRC-Fraction",src);ncfg.Set("LFG-MomentumDependentErmv",bool(momdep));ncfg.Set("LFG-ForcePositiveErmv",bool(positive));ncfg.Set("LFG-UseMBDistForNegativeErmv",false);
  // Match the native first-sorted-isotope-by-Z removal lookup, making its
  // selected XML consumer explicit rather than overriding an ignored key.
  const std::string prefix="RFG-NucRemovalE@Pdg=";std::string removal_key;
  for(const auto &item:ncfg.GetItemMap())if(item.first.find(prefix)==0){long long pdg=std::stoll(item.first.substr(prefix.size()));if((pdg/10000)%1000==z){removal_key=item.first;break;}}
  if(removal_key.empty())removal_key=prefix+std::to_string(ion);ncfg.Set(removal_key,offset);ncfg.RestoreItemLocks();ncfg.Lock();LocalFGM local;local.Configure(ncfg);
  const double mi=target->HitNucMass(),mf=PDGLibrary::Instance()->Find(probe>0?2212:2112)->Mass(),ml=PDGLibrary::Instance()->Find(abs(probe)-1)->Mass(),kf=local.LocalFermiMomentum(*target,hit,radius);
  auto er=[&](double p){return momdep?(std::sqrt(mi*mi+kf*kf)-mi)+offset-(std::sqrt(mi*mi+p*p)-mi):offset;};
  std::unique_ptr<TH1D> histogram(local.ProbDistro(*target,radius));double cap=pmax;
  if(positive&&er(pmax)<0){double lo=0,hi=pmax;for(int i=0;i<80;++i){double mid=(lo+hi)/2;if(er(mid)>0)lo=mid;else hi=mid;}cap=(lo+hi)/2;}
  double acceptance=0.;Rule momentum;const double pauli=blocker->GetFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius),join=std::sqrt(std::max(0.,mf*mf+pauli*pauli-mi*mi));
  if(std::stoi(argv[3])&&mode!="OnShell"&&join>0&&join<cap){double firstmass=0,secondmass=0;const auto first=gaussian_histogram(*histogram,join,porder,firstmass),second=gaussian_histogram(*histogram,cap,porder,secondmass,join);acceptance=firstmass+secondmass;for(auto [x,w]:first)momentum.emplace_back(x,w*firstmass/acceptance);for(auto [x,w]:second)momentum.emplace_back(x,w*secondmass/acceptance);}
  else momentum=gaussian_histogram(*histogram,cap,porder,acceptance);
  if(momentum.empty()||only_index>=int(momentum.size()))throw std::runtime_error("Empty native measure or missing momentum index");const auto directions=legendre_rule(corder);
  auto mass=[](int aa,int zz){auto *p=PDGLibrary::Instance()->Find(1000000000+10000*zz+10*aa);return p?p->Mass():0.;};
  const double nucleus=target->Mass(),remnant=mass(a-1,z-(hit==2212)),isobar=mass(a,z+(probe>0?1:-1));
  const auto binding_mode=utils::StringToQELBindingMode(mode);double total=0.,total_error=0.;unsigned long calls=0;int failures=0;
  out<<"{\"type\":\"profile\",\"case\":"<<count<<",\"probe\":"<<probe<<",\"a\":"<<a<<",\"z\":"<<z<<",\"energy\":"<<energy<<",\"radius\":"<<radius<<",\"binding_mode\":"<<quote(mode)<<",\"nucleus_mass\":"<<nucleus<<",\"remnant_mass\":"<<remnant<<",\"isobar_mass\":"<<isobar<<",\"kf\":"<<kf<<",\"selected_removal_key\":"<<quote(removal_key)<<",\"acceptance\":"<<acceptance<<",\"pauli_momentum_join\":"<<join<<",\"momentum_nodes\":"<<momentum.size()<<",\"momentum_order_per_piece\":"<<porder<<",\"orientation_order\":"<<corder<<",\"only_momentum_index\":"<<only_index<<",\"nuclear_registry\":";registry(out,local.GetConfig());out<<",\"public_prob_checks\":[";bool first_check=true;for(double momentum_check:{.05*pmax,.2*pmax,.6*pmax}){if(!first_check)out<<',';first_check=false;int bin=histogram->FindBin(momentum_check);out<<'['<<momentum_check<<','<<histogram->GetBinContent(bin)*histogram->GetBinWidth(bin)<<','<<local.Prob(momentum_check,-1,*target,radius)<<']';}out<<"]}\n";out.flush();
  for(int ip=0;ip<int(momentum.size());++ip){
   if(only_index>=0&&ip!=only_index)continue;const auto [p,pw]=momentum[ip];local.SetRemovalEnergy(er(p));local.SetMomentum3(TVector3(p,0,0));double binding=0.;utils::BindHitNucleon(*interaction,local,binding,binding_mode);double eb=target->HitNucP4().E();if(!(eb*eb>p*p&&eb>0))throw std::runtime_error("Invalid bound initial state");
   const double edge=(eb*eb-p*p+2*energy*eb-std::pow(mf+ml,2))/(2*energy*p),width=std::clamp(edge,-1.,1.)+1;double partial=0.,error=0.;unsigned long nodecalls=0;int nodefailures=0;
   const double recoil_energy=std::stoi(argv[3])?std::max(std::sqrt(mi*mi+p*p),std::sqrt(mf*mf+pauli*pauli)):std::sqrt(mi*mi+p*p);
   const auto orientation_edges=orientation_partition(p,eb,mi,mf,ml,energy,recoil_energy,mode!="OnShell",controls::kMinQ2Limit,width-1);
   for(size_t panel=1;panel<orientation_edges.size();++panel)for(auto [u,w]:directions){
    const double panel_width=orientation_edges[panel]-orientation_edges[panel-1];if(panel_width==0)continue;const double c=orientation_edges[panel-1]+panel_width*u*u*(3-2*u),cw=panel_width*3*u*(1-u)*w;local.SetMomentum3(TVector3(p*std::sqrt(1-c*c),0,p*c));local.SetRemovalEnergy(er(p));utils::BindHitNucleon(*interaction,local,binding,binding_mode);
    AngularNative projection(interaction.get(),&local,&model,binding_mode,binding,bool(std::stoi(argv[3])),blocker->GetFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius),reltol);const auto result=projection.integrate();partial+=cw*result.value;error+=cw*result.error;nodecalls+=result.calls;nodefailures+=result.failures;
   }
   total+=pw*partial;total_error+=pw*error;calls+=nodecalls;failures+=nodefailures;
   out<<"{\"type\":\"momentum_partial\",\"case\":"<<count<<",\"index\":"<<ip<<",\"momentum\":"<<p<<",\"removal\":"<<er(p)<<",\"weight\":"<<pw<<",\"threshold_fraction\":"<<width/2<<",\"partial_angular_average\":"<<partial<<",\"weighted_value\":"<<pw*partial<<",\"estimated_angular_error\":"<<"null"<<",\"calls\":"<<nodecalls<<",\"failures\":"<<nodefailures<<"}\n";out.flush();
   std::cout<<"Fixed-radius case "<<count<<" momentum "<<ip+1<<"/"<<momentum.size()<<" calls "<<nodecalls<<" failures "<<nodefailures<<std::endl;
  }
  if(!std::isfinite(total))throw std::runtime_error("Nonfinite fixed-radius result");
  out<<"{\"type\":\"integral\",\"case\":"<<count<<",\"value\":"<<total<<",\"estimated_angular_error\":"<<"null"<<",\"calls\":"<<calls<<",\"failures\":"<<failures<<",\"complete_momentum_average\":"<<(only_index<0?"true":"false")<<"}\n";out.flush();++count;
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");out.flush();std::cout<<"Nuclear COM completed "<<count<<" states\n";std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
