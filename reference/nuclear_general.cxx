// Development-only direct GENIE oracle. No copied nuclear formula is used.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <cmath>
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Interaction/Target.h"
#include "Framework/Conventions/Units.h"
#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/NuclearState/LocalFGM.h"
#include "Physics/NuclearState/FGMBodekRitchie.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Framework/Numerical/RandomGen.h"
#include "Framework/Registry/Registry.h"

int main(int argc,char **argv) try {
  using namespace genie;
  if(argc<8)throw std::runtime_error("nuclear_general local|br A Z neutron radius OUTPUT Pmax [KEY=VALUE ...]");
  const std::string mode=argv[1]; const int a=std::stoi(argv[2]),z=std::stoi(argv[3]);
  const bool neutron=std::stoi(argv[4]); const double r=std::stod(argv[5]),pmax=std::stod(argv[7]);
  if(std::ifstream(argv[6]).good())throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->BuildTune();
  const std::string algname=mode=="local"?"genie::LocalFGM":"genie::FGMBodekRitchie";
  if(mode!="local"&&mode!="br")throw std::runtime_error("Unknown mode");
  // Adopt fresh algorithm before its first probability-cache construction.
  const Algorithm *base=AlgFactory::Instance()->GetAlgorithm(algname,"Default");
  std::unique_ptr<Algorithm> alg(mode=="local"?static_cast<Algorithm*>(new LocalFGM):static_cast<Algorithm*>(new FGMBodekRitchie));
  auto *model=dynamic_cast<NuclearModelI*>(alg.get()); if(!model)throw std::runtime_error("Missing model");
  Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();
  cfg.Set(mode=="local"?"LFG-MomentumMax":"MomentumMax",pmax);
  for(int i=8;i<argc;++i){std::string s=argv[i];auto pos=s.rfind('=');if(pos==std::string::npos)throw std::runtime_error("Bad override");
    const auto key=s.substr(0,pos),v=s.substr(pos+1);
    if(v=="true"||v=="false")cfg.Set(key,v=="true");else cfg.Set(key,std::stod(v));
  }
  cfg.RestoreItemLocks();cfg.Lock();alg->Configure(cfg);
  const std::string table=cfg.Exists("FermiMomentumTable")?cfg.GetString("FermiMomentumTable"):AlgConfigPool::Instance()->GlobalParameterList()->GetString("FermiMomentumTable");
  Target target(z,a,neutron?2112:2212);const int nbins=int(1000*pmax);
  const double kf=mode=="local"?model->LocalFermiMomentum(target,target.HitNucPdg(),r):model->FermiMomentum(target,target.HitNucPdg());
  std::ofstream out(argv[6]);out<<std::setprecision(17);
  out<<"{\"fermi_table\":\""<<table<<"\",\"a\":"<<a<<",\"z\":"<<z<<",\"neutron\":"<<int(neutron)<<",\"r\":"<<r<<",\"kf\":"<<kf
     <<",\"density\":"<<utils::nuclear::Density(r,a)<<",\"hbarc\":"<<1/units::fermi
     <<",\"binding_formula\":"<<utils::nuclear::BindEnergyPerNucleon(target)
     <<",\"binding_parameterized\":"<<utils::nuclear::BindEnergyPerNucleonParametrization(target)
     <<",\"fermi_isoscalar_parameterized\":"<<utils::nuclear::FermiMomentumForIsoscalarNucleonParametrization(target)
     <<",\"nucleon_mass\":"<<target.HitNucMass()<<",\"probabilities\":[";
  for(int i=0;i<nbins;++i){if(i)out<<',';out<<model->Prob((i+.5)*pmax/nbins,-1,target,r);}
  out<<"],\"samples\":[";
  RandomGen::Instance()->SetSeed(2671);
  for(int i=0;i<12;++i){model->GenerateNucleon(target,r);if(i)out<<',';
    out<<"["<<model->Momentum()<<","<<model->RemovalEnergy()<<"]";}
  out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write error");
  std::cout<<"Completed "<<mode<<" A="<<a<<" Z="<<z<<" r="<<r<<" bins="<<nbins<<std::endl;
  std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
