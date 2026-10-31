// Direct native Patton CEvNS oracle; no copied cross-section physics formula.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <Math/Integrator.h>
#include <Math/Functor.h>
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Physics/Coherent/XSection/PattonCEvNSPXSec.h"
#include "Physics/Coherent/XSection/NuclDensityMomentIntegrand.h"
#include "Framework/Registry/Registry.h"

int main(int argc,char **argv) try {
  using namespace genie;
  if(argc!=8)throw std::runtime_error("cevns A Z upper_multiplier weinberg default|tight INPUT OUTPUT");
  int a=std::stoi(argv[1]),z=std::stoi(argv[2]);double upper=std::stod(argv[3]),thw=std::stod(argv[4]);
  bool tight=std::string(argv[5])=="tight";
  if(std::ifstream(argv[7]).good())throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->BuildTune();
  auto *fac=AlgFactory::Instance();
  auto *integrator=const_cast<Algorithm*>(fac->GetAlgorithm("genie::CEvNSXSec","Default"));
  Registry icfg(integrator->GetConfig());icfg.UnLock();icfg.InhibitItemLocks();
  if(tight)icfg.Set("gsl-relative-tolerance",1e-10);
  icfg.RestoreItemLocks();icfg.Lock();integrator->Configure(icfg);
  auto *base=fac->GetAlgorithm("genie::PattonCEvNSPXSec","Default");
  std::unique_ptr<PattonCEvNSPXSec> model(new PattonCEvNSPXSec);
  Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();
  cfg.Set("nuclear-density-moment-gsl-upper-limit",upper);cfg.Set("WeinbergAngle",thw);
  if(tight){cfg.Set("nuclear-density-moment-gsl-rel-tol",1e-10);cfg.Set("nuclear-density-moment-gsl-abs-tol",1e-12);}
  cfg.RestoreItemLocks();cfg.Lock();model->Configure(cfg);
  std::ifstream in(argv[6]);std::ofstream out(argv[7]);out<<std::setprecision(17);
  Target tgt(z,a);const double mass=tgt.Mass();
  out<<"{\"mass\":"<<mass<<",\"gf\":"<<constants::kGF<<",\"hbarc\":"<<1/units::fm<<",\"radius_coefficient\":"<<constants::kNucRo<<",\"radius\":"<<utils::nuclear::Radius(a)<<",\"moments\":[";
  for(int k=0;k<=6;k+=2){utils::gsl::wrap::NuclDensityMomentIntegrand f(a,k);ROOT::Math::Integrator ig(f,ROOT::Math::IntegrationOneDim::kADAPTIVE,tight?1e-12:1.,tight?1e-10:1e-3,10000);if(k)out<<',';out<<2*constants::kPi*ig.Integral(0,upper*utils::nuclear::Radius(a));}
  out<<"],\"points\":[";int probe,count=0;double energy,q2;bool total;
  while(in>>probe>>energy>>q2>>total){
    std::unique_ptr<Interaction> state(Interaction::CEvNS(tgt.Pdg(),probe,energy));state->KinePtr()->SetQ2(q2);
    if(count++)out<<',';
    out<<"{\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"q2\":"<<q2<<",\"valid_process\":"<<model->ValidProcess(state.get())<<",\"valid_kinematics\":"<<model->ValidKinematics(state.get())<<",\"dta\":"<<model->XSec(state.get(),kPSTAfE)<<",\"dq2\":"<<model->XSec(state.get(),kPSQ2fE);
    if(total){
      out<<",\"total\":"<<model->Integral(state.get());
      ROOT::Math::Functor1D fun([&](double x){state->KinePtr()->SetQ2(x);return model->XSec(state.get(),kPSQ2fE);});
      ROOT::Math::Integrator ig(fun,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-28,1e-10,10000);
      out<<",\"projection_total\":"<<ig.Integral(1e-12,4*energy*energy);
    }out<<"}";
  }
  if(!in.eof())throw std::runtime_error("Malformed input");out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Output failure");std::cout<<"Completed Patton A="<<a<<" Z="<<z<<" upper="<<upper<<" points="<<count<<std::endl;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
