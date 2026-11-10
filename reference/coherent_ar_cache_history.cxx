// Read-only AR native cache history. No alternate current implementation.
#include <cmath>
#include <fstream>
#include <memory>
#include <vector>
#include <TMath.h>
#include <Math/SMatrix.h>
#include <Math/SVector.h>
#include <Math/LorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/Algorithm.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Physics/Coherent/XSection/ARSampledNucleus.h"
#include "Physics/Coherent/XSection/ARConstants.h"
#include "Physics/Coherent/XSection/ARWavefunction.h"
#include "Physics/NuclearState/NuclearUtils.h"
#define private public
#include "Physics/Coherent/XSection/AlvarezRusoCOHPiPXSec.h"
#include "Physics/Coherent/XSection/AlvarezRusoCOHPiPDXSec.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;

std::unique_ptr<Interaction> make(int target, int probe, bool cc, double el) {
 const double energy=1.,tl=.12,tp=.15,phi=.3;
 const int pion=cc?(probe>0?211:-211):111;
 std::unique_ptr<Interaction> state(cc?Interaction::COHCC(target,probe,pion,energy):Interaction::COHNC(target,probe,pion,energy));
 const double ml=state->FSPrimLepton()->Mass(),mpi=cc?constants::kPionMass:constants::kPi0Mass;
 const double nu=energy-el,pl=std::sqrt(el*el-ml*ml),pp=std::sqrt(nu*nu-mpi*mpi);
 TLorentzVector lepton(pl*std::sin(tl),0.,pl*std::cos(tl),el),beam(0.,0.,energy,energy);
 TLorentzVector hadron(pp*std::sin(tp)*std::cos(phi),pp*std::sin(tp)*std::sin(phi),pp*std::cos(tp),nu);
 state->KinePtr()->Setx(-(beam-lepton).Mag2()/(2*nu*constants::kNucleonMass));
 state->KinePtr()->Sety(nu/energy);
 utils::kinematics::UpdateWQ2FromXY(state.get());
 state->KinePtr()->SetFSLeptonP4(lepton);
 state->KinePtr()->SetHadSystP4(hadron);
 return state;
}

int main(int argc,char** argv) try {
 if(argc!=2||std::ifstream(argv[1]).good())throw std::runtime_error("new output path required");
 auto* run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto* model=dynamic_cast<const AlvarezRusoCOHPiPXSec*>(AlgFactory::Instance()->GetAlgorithm("genie::AlvarezRusoCOHPiPXSec","Default"));
 if(!model)throw std::runtime_error("AR factory failed");
 std::ofstream out(argv[1]);out<<std::setprecision(17);
 out<<"{\"registry\":";registry(out,model->GetConfig());out<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 const int carbon=1000060120,argon=1000180400;
 auto retained=make(carbon,14,false,.65);
 auto eval=[&](const char* tag,const Interaction* state) {
  if(!model->ValidKinematics(state))throw std::runtime_error("Expected supported cache probe");
  double value=model->XSec(state,kPSElOlOpifE);
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite cache probe");
  out<<"{\"case\":"<<quote(tag)<<",\"value\":"<<value<<",\"cached_wave_pion_energy_fm_minus_one\":"
     <<model->fMultidiff->fLastE_pi<<",\"requested_pion_energy_GeV\":"<<state->Kine().HadSystP4().E()<<"}\n";
  out.flush();
  std::cout<<tag<<" saved\n"<<std::flush;
 };
 eval("initial",retained.get());
 auto near=make(carbon,14,false,.65+5e-12);
 retained->Copy(*near);eval("near_reused",retained.get());
 auto changed=make(argon,-14,true,.65+5e-12);
 retained->Copy(*changed);eval("target_flavor_reused",retained.get());
 eval("near_fresh",near.get());
 eval("target_flavor_fresh",changed.get());
 auto far=make(argon,-14,true,.65+5e-8);
 changed->Copy(*far);eval("far_reused",changed.get());
 eval("far_fresh",far.get());
 return out?0:3;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 2;}
