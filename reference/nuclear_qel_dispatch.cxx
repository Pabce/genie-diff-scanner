// Native NewQEL branch/state observer. Returned adaptive rates are not promoted.
// No GENIE source/layout mutation and no event generation.
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <TVector3.h>
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Numerical/RandomGen.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/NuclearState/NuclearModelI.h"
#define private public
#include "Physics/NuclearState/NuclearModelMap.h"
#include "Physics/NuclearState/LocalFGM.h"
#undef private
#include "Physics/QuasiElastic/XSection/LwlynSmithQELCCPXSec.h"
#include "Physics/QuasiElastic/XSection/NewQELXSec.h"
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void vector_json(std::ostream&out,const TVector3&p){out<<'['<<p.X()<<','<<p.Y()<<','<<p.Z()<<']';}
int main(int argc,char**argv)try{
 if(argc!=2)throw std::runtime_error("nuclear_qel_dispatch OUTPUT");
 if(std::ifstream(argv[1]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 tunable->Set("LFG-MomentumMax",1.0005);tunable->Set("LFG-MomentumCutOff",.70037);tunable->Set("SRC-Fraction",.2);
 tunable->Set("LFG-MomentumDependentErmv",true);tunable->Set("LFG-ForcePositiveErmv",true);tunable->Set("LFG-UseMBDistForNegativeErmv",false);
 tunable->Set("RFG-NucRemovalE@Pdg=1000060120",.0317);tunable->RestoreItemLocks();tunable->Lock();
 const auto *base=AlgFactory::Instance()->GetAlgorithm("genie::LwlynSmithQELCCPXSec","Dipole");
 Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("IntegralNuclearInfluenceCutoffEnergy",10.);cfg.Set("IntegralNucleonBindingMode",std::string("UseNuclearModel"));cfg.Set("DoPauliBlocking",true);cfg.RestoreItemLocks();cfg.Lock();
 LwlynSmithQELCCPXSec model;model.Configure(cfg);
 const auto *nuclear=dynamic_cast<const NuclearModelMap*>(model.SubAlg("IntegralNuclearModel"));
 if(!nuclear)throw std::runtime_error("Expected resolved NuclearModelMap");
 Target target(6,12,2112);auto *local=const_cast<LocalFGM*>(dynamic_cast<const LocalFGM*>(nuclear->SelectModel(target)));
 if(!local)throw std::runtime_error("Expected resolved LocalFGM child");
 const auto loaded=local->fNucRmvE.find(6);if(loaded==local->fNucRmvE.end()||loaded->second!=.0317)throw std::runtime_error("Removal-map resolution mismatch");
 auto *native_integrator=dynamic_cast<const NewQELXSec*>(model.SubAlg("XSec-Integrator"));if(!native_integrator)throw std::runtime_error("Expected native NewQELXSec");
 std::ofstream out(argv[1]);out<<std::setprecision(17);
 out<<"{\"scope\":\"Native branch/state observation only; adaptive values unqualified\",\"fixture\":\"Direct LS/Dipole after G21 bootstrap\",\"model_registry\":";registry(out,model.GetConfig());out<<",\"map_registry\":";registry(out,nuclear->GetConfig());out<<",\"selected_child\":\"genie::LocalFGM\",\"child_registry\":";registry(out,local->GetConfig());
 out<<",\"resolved_removal_offset\":"<<loaded->second<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";out.flush();
 const double cutoff=10.;const double energies[]={std::nextafter(cutoff,0.),cutoff,std::nextafter(cutoff,std::numeric_limits<double>::infinity()),12.};
 for(int index=0;index<4;++index){
  const bool average=index!=3;const double energy=energies[index];const long seed=1729;
  Registry ic(native_integrator->GetConfig());ic.UnLock();ic.InhibitItemLocks();ic.Set("AverageOverNucleons",average);ic.Set("NumNucleonThrows",1);ic.Set("gsl-relative-tolerance",1e-5);ic.Set("gsl-max-eval",100000);ic.RestoreItemLocks();ic.Lock();NewQELXSec integrator;integrator.Configure(ic);
  std::unique_ptr<Interaction> interaction(Interaction::QELCC(1000060120,2112,14,energy));interaction->InitState().TgtPtr()->SetHitNucPosition(1.3);
  nuclear->SetMomentum3(TVector3(.1,0,.15));nuclear->SetRemovalEnergy(.041);local->SetMomentum3(TVector3(.03,0,.04));local->SetRemovalEnergy(.023);
  RandomGen::Instance()->SetSeed(seed);
  std::cout<<"Native NewQEL dispatch case "<<index+1<<"/4 E="<<std::setprecision(17)<<energy<<" average="<<average<<std::endl;
  const double returned=integrator.Integrate(&model,interaction.get());
  const double mi=target.HitNucMass(),kf=local->LocalFermiMomentum(target,2112,0.);
  const double er_from_latent=std::sqrt(mi*mi+kf*kf)+loaded->second-std::sqrt(mi*mi+local->Momentum3().Mag2());
  out<<"{\"case\":"<<index<<",\"energy\":"<<energy<<",\"cutoff\":"<<cutoff<<",\"average\":"<<(average?"true":"false")<<",\"seed\":"<<seed<<",\"integrator_registry\":";registry(out,integrator.GetConfig());
  out<<",\"model_momentum\":";vector_json(out,nuclear->Momentum3());out<<",\"child_latent_momentum\":";vector_json(out,local->Momentum3());
  out<<",\"model_removal\":"<<nuclear->RemovalEnergy()<<",\"child_removal\":"<<local->RemovalEnergy()<<",\"radius_zero_removal_from_latent\":"<<er_from_latent<<",\"radius_zero_kf\":"<<kf<<",\"returned_adaptive_value_unqualified\":";
  if(std::isfinite(returned))out<<returned;else out<<"null";out<<"}\n";out.flush();
 }
 if(!out)throw std::runtime_error("Output failure");std::cout<<"Native branch/state observation complete\n";std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
