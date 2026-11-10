// Observe the owning helper and the same linked ROOT/GSL replay separately.
#include <cmath>
#include <fstream>
#include <iostream>
#include <Math/Functor.h>
#include <Math/Integrator.h>
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Physics/NuElectron/XSection/BardinIMDRadCorPXSec.h"

using namespace genie;
struct Li2Access {
  using type=double (BardinIMDRadCorPXSec::*)(double) const;
  friend type helper(Li2Access);
};
template<typename Tag,typename Tag::type Method> struct PrivateMethod {
  friend typename Tag::type helper(Tag) { return Method; }
};
template struct PrivateMethod<Li2Access,&BardinIMDRadCorPXSec::Li2>;

int main(int argc,char** argv) try {
  if(argc!=3) throw std::runtime_error("usage: bardin_helper_observer INPUT OUTPUT");
  if(std::ifstream(argv[2]).good()) throw std::runtime_error("Output exists");
  auto* run=RunOpt::Instance();
  run->SetTuneName("G21_11a_00_000");
  run->SetEventGeneratorList("IMD");
  run->EnableBareXSecPreCalc(false);
  run->BuildTune();
  const auto* model=dynamic_cast<const BardinIMDRadCorPXSec*>(
    AlgFactory::Instance()->GetAlgorithm("genie::BardinIMDRadCorPXSec","Default"));
  if(!model) throw std::runtime_error("Missing actual native Bardin");
  std::ifstream in(argv[1]);
  std::ofstream out(argv[2]);
  if(!in || !out) throw std::runtime_error("Open failed");
  out<<std::setprecision(17);
  double z;
  size_t rows=0;
  while(in>>z) {
    if(!std::isfinite(z) || z < -100000 || z > 1) throw std::runtime_error("Outside physical z range");
    utils::gsl::wrap::BardinIMDRadCorIntegrand delegate(z);
    size_t calls=0;
    ROOT::Math::Functor1D counted([&](double t){++calls;return delegate(t);});
    ROOT::Math::Integrator integrator(counted,ROOT::Math::IntegrationOneDim::kADAPTIVE,1.,1e-4,100000);
    const double value=integrator.Integral(.01,.99);
    const double owned=(model->*helper(Li2Access{}))(z);
    out<<"{\"z\":"<<z<<",\"owning_value\":"<<owned<<",\"replay_value\":"<<value
       <<",\"status\":"<<integrator.Status()<<",\"error\":"<<integrator.Error()
       <<",\"callbacks\":"<<calls<<",\"neval\":"<<integrator.NEval()
       <<",\"rule\":"<<integrator.Options().NPoints()<<"}\n";
    if(++rows%256==0) {out.flush(); std::cout<<"Bardin Li2 points "<<rows<<std::endl;}
  }
  if(!in.eof() || !out) throw std::runtime_error("Incomplete input/output");
  std::cout<<"Bardin Li2 complete "<<rows<<std::endl;
  return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 2; }
