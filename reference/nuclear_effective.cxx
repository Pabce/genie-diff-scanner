// Development-only linked native EffectiveSF measure. No native source changes.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <TH1D.h>
#include "Physics/NuclearState/NuclearModelI.h"
#define private public
#include "Physics/NuclearState/EffectiveSF.h"
#undef private
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Interaction/Target.h"
#include "Framework/Registry/Registry.h"
#include "Framework/Numerical/RandomGen.h"
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char **argv)try{
 using namespace genie;
 if(argc<5)throw std::runtime_error("nuclear_effective A Z neutron OUTPUT [KEY=VALUE ...]");
 if(std::ifstream(argv[4]).good())throw std::runtime_error("Output exists");
 unsetenv("GXMLPATH");RunOpt::Instance()->SetTuneName("G21_11a_00_000");RunOpt::Instance()->BuildTune();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::EffectiveSF","Default");Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();
 for(int i=5;i<argc;++i){std::string item=argv[i];auto equals=item.rfind('=');if(equals==std::string::npos)throw std::runtime_error("Bad override");const auto key=item.substr(0,equals),value=item.substr(equals+1);if(value=="true"||value=="false")cfg.Set(key,value=="true");else cfg.Set(key,std::stod(value));}
 cfg.RestoreItemLocks();cfg.Lock();EffectiveSF model;model.Configure(cfg);Target target(std::stoi(argv[2]),std::stoi(argv[1]),std::stoi(argv[3])?2112:2212);
 const double pmax=cfg.GetDoubleDef("MomentumMax",1.);const int bins=int(1000*pmax);
 std::ofstream out(argv[4]);out<<std::setprecision(17)<<"{\"registry\":";registry(out,cfg);
 out<<",\"binding\":"<<model.ReturnBindingEnergy(target)<<",\"fraction\":"<<model.Returnf1p1h(target)<<",\"modifier\":"<<model.GetTransEnh1p1hMod(target)<<",\"probabilities\":[";
 for(int i=0;i<bins;++i){if(i)out<<',';out<<model.Prob((i+.5)*pmax/bins,-1,target);}
 out<<"],\"samples\":[";RandomGen::Instance()->SetSeed(2671);
 for(int i=0;i<12;++i){model.GenerateNucleon(target);if(i)out<<',';out<<'['<<model.Momentum()<<','<<model.RemovalEnergy()<<','<<int(model.GetFermiMoverInteractionType())<<']';}
 out<<"],\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write error");std::cout<<"EffectiveSF completed "<<bins<<" bins\n";std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
