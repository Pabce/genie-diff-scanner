// Independent native expectation over retained LocalFGM removal at physical p=0.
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
#include "nuclear_qel_stationary_fixed_native.h"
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
void p4(std::ostream&out,const TLorentzVector&v){out<<'['<<v.Px()<<','<<v.Py()<<','<<v.Pz()<<','<<v.E()<<']';}
int main(int argc,char **argv)try{
 if(argc<7)throw std::runtime_error("nuclear_qel_high_energy INPUT OUTPUT DO_PAULI RELTOL Q_ORDER PHI_ORDER [XML_KEY=DOUBLE ...]");if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");unsetenv("GXMLPATH");
 fixed_angular_q_order=std::stoi(argv[5]);fixed_angular_phi_order=std::stoi(argv[6]);if(fixed_angular_q_order<2||fixed_angular_phi_order<2)throw std::runtime_error("Invalid angular order");
 gsl_set_error_handler_off();const double reltol=std::stod(argv[4]);if(!(reltol>0&&reltol<.1))throw std::runtime_error("Invalid relative tolerance");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=7;i<argc;++i){std::string s=argv[i];auto eq=s.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");tunable->Set(s.substr(0,eq),std::stod(s.substr(eq+1)));}tunable->RestoreItemLocks();tunable->Lock();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::LwlynSmithQELCCPXSec","Dipole");Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("DoPauliBlocking",bool(std::stoi(argv[3])));cfg.RestoreItemLocks();cfg.Lock();LwlynSmithQELCCPXSec model;model.Configure(cfg);
 auto *nuclear=dynamic_cast<const NuclearModelI*>(model.SubAlg("IntegralNuclearModel"));auto *blocker=dynamic_cast<const PauliBlocker*>(model.SubAlg("PauliBlockerAlg"));if(!nuclear||!blocker)throw std::runtime_error("Missing nuclear services");
 std::ofstream out(argv[2]);std::ifstream in(argv[1]);out<<std::setprecision(17)<<"{\"angular_projection\":\"stationary-unsquared-cubic-linear-Q2-and-linear-phi\",\"angular_q_order\":"<<fixed_angular_q_order<<",\"angular_phi_order\":"<<fixed_angular_phi_order<<",\"angular_error_available\":false,\"registry\":";registry(out,model.GetConfig());auto *ff=model.SubAlg("FormFactorsAlg");out<<",\"ff_registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());out<<",\"nuclear_registry\":";registry(out,nuclear->GetConfig());out<<",\"pauli_registry\":";registry(out,blocker->GetConfig());out<<",\"masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"gf\":"<<constants::kGF<<",\"pion_mass\":"<<constants::kPionMass<<",\"average_nucleon_mass\":"<<constants::kNucleonMass<<",\"local_hbarc\":"<<1/units::fermi<<",\"pauli_hbarc\":"<<constants::kLightSpeed*constants::kPlankConstant/units::fermi<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int probe,a,z,momdep,positive,porder,only_index;double energy,pmax,cutoff,src,offset;std::string mode;size_t count=0;
 while(in>>probe>>a>>z>>energy>>pmax>>cutoff>>src>>offset>>momdep>>positive>>mode>>porder>>only_index){
  if(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16)throw std::runtime_error("Unsupported probe");
  if(porder<2||only_index>=porder||(momdep!=0&&momdep!=1)||(positive!=0&&positive!=1))throw std::runtime_error("Invalid quadrature/switch");
  const double radius=0.;const int hit=probe>0?2112:2212,ion=1000000000+10000*z+10*a;
  std::unique_ptr<Interaction> interaction(Interaction::QELCC(ion,hit,probe,energy));auto *target=interaction->InitState().TgtPtr();target->SetHitNucPosition(radius);interaction->KinePtr()->SetQ2(0.);
  Registry ncfg(nuclear->GetConfig());ncfg.UnLock();ncfg.InhibitItemLocks();
  ncfg.Set("LFG-MomentumMax",pmax);ncfg.Set("LFG-MomentumCutOff",cutoff);ncfg.Set("SRC-Fraction",src);ncfg.Set("LFG-MomentumDependentErmv",bool(momdep));ncfg.Set("LFG-ForcePositiveErmv",bool(positive));ncfg.Set("LFG-UseMBDistForNegativeErmv",false);
  const std::string prefix="RFG-NucRemovalE@Pdg=";std::string removal_key;
  for(const auto &item:ncfg.GetItemMap())if(item.first.find(prefix)==0){long long pdg=std::stoll(item.first.substr(prefix.size()));if((pdg/10000)%1000==z){removal_key=item.first;break;}}
  if(removal_key.empty())removal_key=prefix+std::to_string(ion);ncfg.Set(removal_key,offset);ncfg.RestoreItemLocks();ncfg.Lock();LocalFGM local;local.Configure(ncfg);
  const auto loaded_removal=local.fNucRmvE.find(z);
  if(loaded_removal==local.fNucRmvE.end()||!std::isfinite(offset)||offset<0||loaded_removal->second!=offset)
   throw std::runtime_error("Requested removal offset differs from native loaded Z map");
  const double resolved_removal_offset=loaded_removal->second;
  const double mi=target->HitNucMass(),kf=local.LocalFermiMomentum(*target,hit,radius);
  auto er=[&](double p){return momdep?(std::sqrt(mi*mi+kf*kf)-mi)+offset-(std::sqrt(mi*mi+p*p)-mi):offset;};
  if(positive&&(er(0)<0||(momdep&&er(0)==0)))throw std::runtime_error("Empty positive-removal measure");
  std::unique_ptr<TH1D> histogram(local.ProbDistro(*target,radius));double cap=pmax;
  if(positive&&er(pmax)<0){double lo=0,hi=pmax;for(int i=0;i<80;++i){double mid=(lo+hi)/2;if(er(mid)>0)lo=mid;else hi=mid;}cap=(lo+hi)/2;}
  double acceptance=0.;const auto momentum=gaussian_histogram(*histogram,cap,porder,acceptance);
  if(momentum.empty()||only_index>=int(momentum.size()))throw std::runtime_error("Empty native latent measure or missing index");
  auto mass=[](int aa,int zz){auto *p=PDGLibrary::Instance()->Find(1000000000+10000*zz+10*aa);return p?p->Mass():0.;};
  const double nucleus=target->Mass(),remnant=mass(a-1,z-(hit==2212)),isobar=mass(a,z+(probe>0?1:-1));
  const auto binding_mode=utils::StringToQELBindingMode(mode);double total=0.,er_mean=0.,er_second=0.;unsigned long calls=0;int failures=0;
  out<<"{\"type\":\"profile\",\"case\":"<<count<<",\"probe\":"<<probe<<",\"a\":"<<a<<",\"z\":"<<z<<",\"energy\":"<<energy<<",\"physical_momentum\":[0,0,0],\"radius\":0,\"binding_mode\":"<<quote(mode)<<",\"nucleus_mass\":"<<nucleus<<",\"remnant_mass\":"<<remnant<<",\"isobar_mass\":"<<isobar<<",\"kf\":"<<kf<<",\"selected_removal_key\":"<<quote(removal_key)<<",\"resolved_removal_offset\":"<<resolved_removal_offset<<",\"acceptance\":"<<acceptance<<",\"cap\":"<<cap<<",\"momentum_nodes\":"<<momentum.size()<<",\"only_momentum_index\":"<<only_index<<",\"nuclear_registry\":";registry(out,local.GetConfig());out<<",\"public_prob_checks\":[";bool first_check=true;for(double pcheck:{.05*pmax,.2*pmax,.6*pmax}){if(!first_check)out<<',';first_check=false;int bin=histogram->FindBin(pcheck);out<<'['<<pcheck<<','<<histogram->GetBinContent(bin)*histogram->GetBinWidth(bin)<<','<<local.Prob(pcheck,-1,*target,radius)<<']';}out<<"]}\n";out.flush();
  for(int ip=0;ip<int(momentum.size());++ip){
   if(only_index>=0&&ip!=only_index)continue;const auto [latent_p,pw]=momentum[ip];
   // Native NewQELXSec retains Er after resetting the generated momentum to 0.
   // This integrates that latent law; no native random-generator result is
   // presented as a deterministic expected value.
   local.SetRemovalEnergy(er(latent_p));local.SetMomentum3(TVector3(0,0,0));double binding=0.;utils::BindHitNucleon(*interaction,local,binding,binding_mode);
   if(!(target->HitNucP4().E()>0)||target->HitNucP4().Vect().Mag2()!=0.)throw std::runtime_error("Invalid stationary state");
   AngularNative projection(interaction.get(),&local,&model,binding_mode,binding,bool(std::stoi(argv[3])),blocker->GetFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius),reltol);const auto result=projection.integrate();
   if(result.failures||!std::isfinite(result.value))throw std::runtime_error("Invalid stationary integral");
   total+=pw*result.value;er_mean+=pw*er(latent_p);er_second+=pw*er(latent_p)*er(latent_p);calls+=result.calls;failures+=result.failures;
   out<<"{\"type\":\"momentum_partial\",\"case\":"<<count<<",\"index\":"<<ip<<",\"latent_momentum\":"<<latent_p<<",\"removal\":"<<er(latent_p)<<",\"weight\":"<<pw<<",\"physical_momentum\":[0,0,0],\"bound_energy\":"<<target->HitNucP4().E()<<",\"stationary_value\":"<<result.value<<",\"weighted_value\":"<<pw*result.value<<",\"calls\":"<<result.calls<<",\"failures\":"<<result.failures<<"}\n";out.flush();
   std::cout<<"Retained-removal case "<<count<<" momentum "<<ip+1<<"/"<<momentum.size()<<" calls "<<result.calls<<" failures "<<result.failures<<std::endl;
  }
  if(!std::isfinite(total))throw std::runtime_error("Nonfinite retained-removal expectation");
  out<<"{\"type\":\"integral\",\"case\":"<<count<<",\"value\":"<<total<<",\"removal_mean\":"<<er_mean<<",\"removal_second_moment\":"<<er_second<<",\"estimated_error\":null,\"calls\":"<<calls<<",\"failures\":"<<failures<<",\"complete_momentum_average\":"<<(only_index<0?"true":"false")<<"}\n";out.flush();++count;
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");out.flush();std::cout<<"Retained-removal completed "<<count<<" cases\n";std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
