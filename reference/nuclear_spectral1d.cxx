// Development oracle for native SF1d spline wrapper and sampler diagnostics.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <cmath>
#include <stdexcept>
#include <vector>
#include <Math/Integrator.h>
#include <Math/Functor.h>
#include "Physics/NuclearState/NuclearModelI.h"
#define private public
#include "Physics/NuclearState/SpectralFunc1d.h"
#undef private
#include "Framework/Numerical/Spline.h"
#include "Framework/Numerical/RandomGen.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Registry/Registry.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Interaction/Target.h"
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char **argv)try{
 using namespace genie;if(argc!=8)throw std::runtime_error("spectral1d A Z useCut useRemoval cutoff removal OUTPUT");
 const int a=std::stoi(argv[1]),z=std::stoi(argv[2]);const bool usecut=std::stoi(argv[3]),userem=std::stoi(argv[4]);const double cutoff=std::stod(argv[5]),removal=std::stod(argv[6]);
 if(std::ifstream(argv[7]).good())throw std::runtime_error("Output exists");unsetenv("GXMLPATH");RunOpt::Instance()->SetTuneName("G21_11a_00_000");RunOpt::Instance()->BuildTune();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::SpectralFunc1d","Default");Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("UseRFGRemovalE",userem);cfg.Set("UseRFGMomentumCutoff",usecut);cfg.Set("RFG-MomentumCutOff",cutoff);cfg.Set("RFG-NucRemovalE@Pdg="+std::to_string(1000000000+10000*z+(z==6?12:56)*10),removal);cfg.RestoreItemLocks();cfg.Lock();SpectralFunc1d model;model.Configure(cfg);Target target(z,a,2212);
 auto *spline=model.fSFk.at(z);auto *w_spline=model.fSFw.at(z);double offset=model.fNucRmvE.count(z)?model.fNucRmvE.at(z):utils::nuclear::BindEnergyPerNucleon(target);
 std::ofstream out(argv[7]);out<<std::setprecision(17)<<"{\"registry\":";registry(out,cfg);out<<",\"ceiling\":"<<model.fMaxProb.at(z)<<",\"offset\":"<<offset<<",\"points\":[";bool first=true;
 auto row=[&](double p){if(!first)out<<',';first=false;out<<'['<<p<<','<<model.Prob(p,-1,target)<<','<<w_spline->Evaluate(p)<<','<<spline->GetAsTSpline()->FindX(p)<<']';};
 for(int i=0;i<spline->NKnots();++i){double p,v;spline->GetKnot(i,p,v);row(p-1e-10);row(p);row(p+1e-10);if(i+1<spline->NKnots())row(p+.01);}
 for(double p:{-.1,0.,.005,.8,.9,1.,cutoff-1e-9,cutoff,cutoff+1e-9})row(p);
 const double maximum=usecut?cutoff:1.;double observedmax=0.,where=0.;
 for(int i=0;i<=10000;++i){const double p=maximum*i/10000;const double value=model.Prob(p,-1,target);if(value>observedmax){observedmax=value;where=p;}}
 out<<"],\"dense_max\":"<<observedmax<<",\"dense_max_at\":"<<where<<",\"raw_moments\":[";
 for(int moment=0;moment<7;++moment){double value=0.;
  auto integrand=[&](double p){double density=model.Prob(p,-1,target);const double w=userem?offset:w_spline->Evaluate(p);switch(moment){case 1:return density*p;case 2:return density*p*p;case 3:return density*w;case 4:return density*p*w;case 5:return density*p*p*w;case 6:return std::min(density,model.fMaxProb.at(z));default:return density;}};
  ROOT::Math::Functor1D f(integrand);ROOT::Math::Integrator integral(ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-12,1e-11,10000);integral.SetFunction(f);
  for(int i=0;i+1<spline->NKnots();++i){double low,high,y;spline->GetKnot(i,low,y);spline->GetKnot(i+1,high,y);high=std::min(high,maximum);if(high>low){value+=integral.Integral(low,high);if(integral.Status()!=0)throw std::runtime_error("Native SF1d projection failed");}}
  if(moment)out<<',';out<<value;
 }
 out<<"],\"samples\":[";RandomGen::Instance()->SetSeed(2671);
 for(int i=0;i<12;++i){model.GenerateNucleon(target);if(i)out<<',';out<<'['<<model.Momentum()<<','<<model.RemovalEnergy()<<']';}
 out<<"],\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write error");std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
