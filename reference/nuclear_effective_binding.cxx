// Development-only direct native FermiMover binding fixture. No ABI changes.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include "Framework/EventGen/EventRecordVisitorI.h"
#include "Framework/GHEP/GHepParticle.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Framework/Interaction/Target.h"
#include "Physics/NuclearState/SRCNuclearRecoil.h"
#include "Physics/NuclearState/SecondNucleonEmissionI.h"
#define private public
#include "Physics/NuclearState/FermiMover.h"
#undef private
#include "Physics/NuclearState/EffectiveSF.h"
#include "Framework/GHEP/GHepRecord.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Registry/Registry.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Numerical/RandomGen.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char **argv)try{
 using namespace genie;
 if(argc!=6)throw std::runtime_error("nuclear_effective_binding neutron channel forceMomDep binding OUTPUT");
 const bool neutron=std::stoi(argv[1]),force=std::stoi(argv[3]);const int channel=std::stoi(argv[2]);const double binding=std::stod(argv[4]);
 if(std::ifstream(argv[5]).good())throw std::runtime_error("Output exists");
 unsetenv("GXMLPATH");RunOpt::Instance()->SetTuneName("G21_11a_00_000");RunOpt::Instance()->BuildTune();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::EffectiveSF","Default");Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();
 cfg.Set("UseElFFTransverseEnhancement",false);cfg.Set("f1p1h@LowA=8;HighA=16",channel==0?1.:0.);cfg.Set("BindingEnergy@LowA=8;HighA=16",binding);cfg.RestoreItemLocks();cfg.Lock();EffectiveSF model;model.Configure(cfg);
 // Inject the already configured model into a development-only FermiMover
 // fixture, avoiding a second global factory copy with different parameters.
 FermiMover mover;mover.fNuclModel=&model;mover.fMomDepErmv=force;mover.fKeepNuclOnMassShell=false;
 const int hit=neutron?2112:2212,other=neutron?2212:2112,probe=neutron?14:-14;
 auto *pdg=PDGLibrary::Instance();const double m=pdg->Find(hit)->Mass(),mo=pdg->Find(other)->Mass(),ma=pdg->Find(1000060120)->Mass(),md=pdg->Find(1000010020)->Mass();
 std::ofstream out(argv[5]);out<<std::setprecision(17)<<"{\"masses\":["<<m<<','<<mo<<','<<ma<<','<<md<<"],\"samples\":[";RandomGen::Instance()->SetSeed(2671);
 for(int i=0;i<12;++i){
  GHepRecord record;record.AttachSummary(Interaction::QELCC(1000060120,hit,probe,10.));
  record.AddParticle(probe,kIStInitialState,-1,-1,-1,-1,0,0,10,10,0,0,0,0);
  record.AddParticle(1000060120,kIStInitialState,-1,-1,2,2,0,0,0,ma,0,0,0,0);
  record.AddParticle(hit,kIStNucleonTarget,1,1,-1,-1,0,0,0,m,0,0,0,0);
  mover.KickHitNucleon(&record);
  const auto *nucleon=record.HitNucleon();if(i)out<<',';out<<'['<<nucleon->P4()->P()<<','<<nucleon->P4()->E()<<','<<nucleon->RemovalEnergy()<<','<<int(model.GetFermiMoverInteractionType())<<']';
 }
 out<<"],\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write error");std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
