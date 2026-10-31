// Development-only projection of linked native LocalFGM histograms.
// The access specifier change exposes one existing nonvirtual method and changes
// no class layout, symbols, source, or linked GENIE ABI. Dependencies are included
// first so the macro applies only to LocalFGM's own access declarations.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>
#include <TH1D.h>
#include "Physics/NuclearState/NuclearModelI.h"
#define private public
#include "Physics/NuclearState/LocalFGM.h"
#undef private
#include "Physics/NuclearState/NuclearUtils.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Interaction/Target.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Registry/Registry.h"
#include "Framework/Messenger/Messenger.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

using Rule=std::vector<std::pair<double,double>>;
Rule gauss(int n) {
  Rule result;
  for(int i=0;i<n;++i) {
    double z=std::cos(M_PI*(i+.75)/(n+.5)),d=0.;
    for(int j=0;j<30;++j) {
      double a=1,b=0;
      for(int k=1;k<=n;++k){double c=b;b=a;a=((2*k-1)*z*b-(k-1)*c)/k;}
      d=n*(z*a-b)/(z*z-1);double next=z-a/d;
      if(std::abs(next-z)<2e-16){z=next;break;}z=next;
    }
    result.emplace_back((z+1)/2,1/((1-z*z)*d*d));
  }
  return result;
}

template<class F> double crossing(F f,double low,double high,double target) {
  const bool ascending=f(high)>f(low);
  for(int i=0;i<70;++i){double mid=(low+high)/2;bool below=f(mid)<target;
    if(below==ascending)low=mid;else high=mid;}
  return (low+high)/2;
}

int main(int argc,char **argv) try {
  using namespace genie;
  if(argc!=14)throw std::runtime_error("nuclear_radial A Z neutron pmax cutoff SRC removal R0 method momdep positive order OUTPUT");
  const int a=std::stoi(argv[1]),z=std::stoi(argv[2]);const bool neutron=std::stoi(argv[3]);
  const double pmax=std::stod(argv[4]),cutoff=std::stod(argv[5]),src=std::stod(argv[6]),removal=std::stod(argv[7]),r0=std::stod(argv[8]);
  const int method=std::stoi(argv[9]);const bool momdep=std::stoi(argv[10]),positive=std::stoi(argv[11]);const int order=std::stoi(argv[12]);
  if(std::ifstream(argv[13]).good())throw std::runtime_error("Output exists");
  unsetenv("GXMLPATH");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->BuildTune();
  Messenger::Instance()->SetPriorityLevel("LocalFGM",log4cpp::Priority::ERROR);
  const auto *base=AlgFactory::Instance()->GetAlgorithm("genie::LocalFGM","Default");
  Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();
  cfg.Set("LFG-MomentumMax",pmax);cfg.Set("LFG-MomentumCutOff",cutoff);cfg.Set("SRC-Fraction",src);
  cfg.Set("LFG-MomentumDependentErmv",momdep);cfg.Set("LFG-ForcePositiveErmv",positive);cfg.Set("LFG-UseMBDistForNegativeErmv",false);
  cfg.Set("RFG-NucRemovalE@Pdg="+std::to_string(1000000000+z*10000+a*10),removal);
  cfg.RestoreItemLocks();cfg.Lock();LocalFGM model;model.Configure(cfg);
  const auto *vertex=AlgFactory::Instance()->GetAlgorithm("genie::VertexGenerator","Default");
  Registry vcfg(vertex->GetConfig());vcfg.UnLock();vcfg.InhibitItemLocks();vcfg.Set("VtxGenerationMethod",method);vcfg.Set("NUCL-R0",r0);vcfg.RestoreItemLocks();vcfg.Lock();
  auto *v=AlgFactory::Instance()->AdoptAlgorithm("genie::VertexGenerator","Default");v->Configure(vcfg);
  Target target(z,a,neutron?2112:2212);const double mass=target.HitNucMass();
  const int bins=int(1000*pmax);const double rmax=r0*std::pow(a,1./3.)*(method==0?1.:3.);
  auto kf=[&](double r){return model.LocalFermiMomentum(target,target.HitNucPdg(),r);};
  // Independently locate the single density maximum by ternary search of the
  // linked service; no analytic density inversion from the JAX implementation.
  double lo=0,hi=rmax;
  for(int i=0;i<100;++i){double p=lo+(hi-lo)/3,q=hi-(hi-lo)/3;if(kf(p)<kf(q))lo=p;else hi=q;}
  const double peak=(lo+hi)/2;
  std::vector<double> bounds{0,rmax};
  auto add=[&](double level){
    if(level>kf(0)&&level<kf(peak))bounds.push_back(crossing(kf,0.,peak,level));
    if(level>kf(rmax)&&level<kf(peak))bounds.push_back(crossing(kf,peak,rmax,level));
  };
  const double dp=pmax/(bins-1);
  for(int i=1;i<bins;++i)add(i*dp);
  if(momdep&&positive)for(int i=1;i<=bins;++i){double energy=std::sqrt(mass*mass+std::pow(i*pmax/bins,2))-removal;if(energy>mass)add(std::sqrt(energy*energy-mass*mass));}
  std::sort(bounds.begin(),bounds.end());bounds.erase(std::unique(bounds.begin(),bounds.end()),bounds.end());
  const auto rq=gauss(order),pq=gauss(8);
  std::array<double,9> sums{};double radialnorm=0.;size_t histograms=0;
  for(size_t shell=1;shell<bounds.size();++shell){
    const double width=bounds[shell]-bounds[shell-1];
    for(auto [u,w]:rq){
      const double r=bounds[shell-1]+width*u,weight=width*w*r*r*(method==0?1.:utils::nuclear::Density(r,a));
      radialnorm+=weight;
      std::unique_ptr<TH1D> histogram(model.ProbDistro(target,r));++histograms;
      const double norm=histogram->Integral("width"),kfnow=kf(r);
      if(!(norm>0)||!std::isfinite(norm)){sums[7]+=weight;continue;}
      auto er=[&](double p){return momdep?(std::sqrt(mass*mass+kfnow*kfnow)-mass)+removal-(std::sqrt(mass*mass+p*p)-mass):removal;};
      double cap=pmax;
      if(positive&&er(pmax)<0){if(er(0)<0)cap=0;else cap=crossing(er,0.,pmax,0.);}
      std::array<double,7> conditional{};double acceptance=0.;
      for(int bin=1;bin<=bins;++bin){
        const double density=histogram->GetBinContent(bin),low=histogram->GetBinLowEdge(bin),high=std::min(low+histogram->GetBinWidth(bin),cap);
        if(!(high>low)||!(density>0))continue;
        acceptance+=density*(high-low);
        for(auto [pu,pw]:pq){double p=low+(high-low)*pu,qw=density*(high-low)*pw,e=er(p);
          std::array<double,7> value{1.,p,p*p,r*r,e,p*p*e,r*r*p*p};
          for(int j=0;j<7;++j)conditional[j]+=qw*value[j];}
      }
      if(!(acceptance>0)||!std::isfinite(acceptance)){sums[7]+=weight;continue;}
      for(int j=0;j<7;++j)sums[j]+=weight*conditional[j]/acceptance;
      sums[8]+=weight*acceptance;
    }
    if(shell%100==0)std::cout<<"radial shell "<<shell<<"/"<<bounds.size()-1<<", histograms="<<histograms<<std::endl;
  }
  std::ofstream out(argv[13]);out<<std::setprecision(17);
  out<<"{\"hbarc\":"<<1/units::fermi<<",\"mass\":"<<mass<<",\"radial_norm\":"<<radialnorm<<",\"rmax\":"<<rmax<<",\"peak\":"<<peak<<",\"shells\":"<<bounds.size()-1<<",\"histograms\":"<<histograms<<",\"values\":[";
  for(int j=0;j<7;++j){if(j)out<<',';out<<sums[j]/radialnorm;}
  out<<"],\"invalid_radial_probability\":"<<sums[7]/radialnorm<<",\"mean_precondition_acceptance\":"<<sums[8]/radialnorm<<",\"public_prob_checks\":[";
  bool first=true;
  for(double r:{0.,.37*rmax,.8*rmax}){
    std::unique_ptr<TH1D> h(model.ProbDistro(target,r));
    for(double p:{.05*pmax,.15*pmax,.3*pmax,.8*pmax}){
      if(!first)out<<',';first=false;const int b=h->FindBin(p);
      out<<'['<<r<<','<<p<<','<<h->GetBinContent(b)*h->GetBinWidth(b)<<','<<model.Prob(p,-1,target,r)<<']';
    }
  }
  out<<"],\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<'"'<<_dyld_get_image_name(i)<<'"';}
#endif
  out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write error");
  std::cout<<"Completed "<<histograms<<" native histograms; invalid radial probability="<<sums[7]/radialnorm<<std::endl;
  std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
