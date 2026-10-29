// Independent adaptive integration of GENIE's BW function, without BWNorm cache.
#define main runtime_export_unused_main
#include "export_genie_runtime.cxx"
#undef main
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/Utils/BWFunc.h"
#include "Framework/Conventions/Constants.h"
#include <Math/Integrator.h>
#include <Math/Functor.h>
int main(int argc,char**argv)try{
 if(argc!=4)throw std::runtime_error("usage: res_norm N0 N1 N2");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->BuildTune();
 double nw[3]={std::stod(argv[1]),std::stod(argv[2]),std::stod(argv[3])};
 std::cout<<"NORMS ["<<std::setprecision(17);
 for(int r=0;r<18;++r){auto id=static_cast<Resonance_t>(r);int l=utils::res::OrbitalAngularMom(id),ir=utils::res::ResonanceIndex(id);double m=utils::res::Mass(id),w=utils::res::Width(id);
  ROOT::Math::Functor1D f([=](double x){return utils::bwfunc::BreitWignerL(x,l,m,w,1.);});
  ROOT::Math::IntegratorOneDim integrator(ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-12,1e-11,100000);integrator.SetFunction(f);
  double edges[]={.001,constants::kNucleonMass-constants::kPi0Mass,constants::kNucleonMass+constants::kPi0Mass,m,m+nw[ir]*w};
  double norm=0;for(int k=0;k<4;++k){norm+=integrator.Integral(edges[k],edges[k+1]);if(integrator.Status()!=0)throw std::runtime_error("Native BW quadrature failed");}
  if(r)std::cout<<',';std::cout<<norm;
 }
 std::cout<<"]\n"<<std::flush;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
