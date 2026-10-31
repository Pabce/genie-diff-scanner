// Development-only native oracle. Upstream algorithms are called unchanged.
#define main runtime_export_unused_main
#include "export_genie_runtime.cxx"
#undef main
#include <memory>
#include "Physics/QuasiElastic/XSection/ELFormFactorsModelI.h"
#include "Physics/QuasiElastic/XSection/AxialFormFactorModelI.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Conventions/Constants.h"

int main(int argc,char **argv) try {
  if(argc<5)throw std::runtime_error("usage: elastic_form_factors ALGORITHM CONFIG INPUT OUTPUT [KEY=VALUE ...]");
  if(std::ifstream(argv[4]).good())throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("EM");run->EnableBareXSecPreCalc(false);run->BuildTune();
  KPhaseSpaceCuts::Instance()->SetQ2MinOverride(.02);
  auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");
  tunable->UnLock();tunable->InhibitItemLocks();
  for(int i=5;i<argc;++i){
    std::string s=argv[i];auto eq=s.find('=');if(eq==std::string::npos)throw std::runtime_error("Invalid override");
    std::string k=s.substr(0,eq),v=s.substr(eq+1);
    if(v=="true"||v=="false")tunable->Set(k,v=="true");
    else if(k=="QEL-Kmax")tunable->Set(k,std::stoi(v));
    else if(v.find("genie::")==0){auto p=v.find('/');tunable->Set(k,RgAlg(v.substr(0,p),v.substr(p+1)));}
    else tunable->Set(k,std::stod(v));
  }
  tunable->RestoreItemLocks();tunable->Lock();
  const Algorithm *alg=AlgFactory::Instance()->GetAlgorithm(argv[1],argv[2]);
  if(!alg)throw std::runtime_error("Unavailable algorithm");
  auto *ff=dynamic_cast<const ELFormFactorsModelI*>(alg);
  auto *af=dynamic_cast<const AxialFormFactorModelI*>(alg);
  auto *xs=dynamic_cast<const XSecAlgorithmI*>(alg);
  if(!ff&&!af&&!xs)throw std::runtime_error("Unsupported interface");
  std::ifstream in(argv[3]);std::ofstream out(argv[4]);out<<std::setprecision(17);
  out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"config\":"<<quote(alg->Id().Config())<<",\"registry\":";registry(out,alg->GetConfig());
  if(xs){out<<",\"ff_registry\":";registry(out,alg->SubAlg("ElasticFormFactorsModel")->GetConfig());}
  out<<",\"proton_mass\":"<<PDGLibrary::Instance()->Find(2212)->Mass()<<",\"neutron_mass\":"<<PDGLibrary::Instance()->Find(2112)->Mass()<<",\"alpha\":"<<constants::kAem<<",\"nb_per_GeV2\":"<<1/units::nb<<",\"constant_proton_mass\":"<<constants::kProtonMass<<",\"constant_neutron_mass\":"<<constants::kNeutronMass<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t n=0;n<_dyld_image_count();++n){if(n)out<<',';out<<quote(_dyld_get_image_name(n));}
#endif
  out<<"]}\n";
  int target,hit,probe,assume;double energy,q2;size_t n=0;
  while(in>>target>>hit>>probe>>energy>>q2>>assume){
    std::unique_ptr<Interaction> state(Interaction::QELEM(target,hit,probe,energy));
    if(!state->InitState().Tgt().IsValidNucleus())throw std::runtime_error("Invalid native target: use ion encoding for free p/n");
    const double ml=PDGLibrary::Instance()->Find(probe)->Mass();
    state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,std::sqrt(energy*energy-ml*ml),energy));
    state->KinePtr()->SetQ2(q2);
    if(assume)state->SetBit(kIAssumeFreeNucleon);
    out<<"{\"target\":"<<target<<",\"hit\":"<<hit<<",\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"q2\":"<<q2<<",\"assume_free\":"<<assume<<",\"value\":[";
    if(ff)out<<ff->Gep(state.get())<<','<<ff->Gmp(state.get())<<','<<ff->Gen(state.get())<<','<<ff->Gmn(state.get());
    else if(af)out<<af->FA(state.get());
    else out<<xs->XSec(state.get(),kPSQ2fE);
    out<<"]}\n";
    if(++n%1000==0){out.flush();std::cout<<"Native elastic progress "<<n<<" points\n"<<std::flush;}
  }
  if(!in.eof()||!out)throw std::runtime_error("Input/output failure");
  std::cout<<"Native elastic completed "<<n<<" points\n";
  return 0;
} catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 2;}
