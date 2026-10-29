#define main runtime_export_unused_main
#include "export_genie_runtime.cxx"
#undef main
#include <memory>
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Conventions/Constants.h"

int main(int argc,char **argv) try {
  if(argc!=3 && argc!=4)throw std::runtime_error("usage: mec_c12 INPUT.txt OUTPUT.jsonl [--sum]");
  if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("EM");
  run->EnableBareXSecPreCalc(false);run->BuildTune();
  KPhaseSpaceCuts::Instance()->SetQ2MinOverride(0.02);
  auto *base=AlgFactory::Instance()->GetAlgorithm("genie::SuSAv2MECPXSec","Default");
  auto *alg=const_cast<Algorithm*>(base);
  auto *x=dynamic_cast<const XSecAlgorithmI*>(alg);
  if(alg->GetConfig().Exists("MECScaleAlg") || alg->GetConfig().Exists("QvalueShifterAlg"))
    throw std::runtime_error("Optional MEC scale or Q-value shifter outside audited profile");
  double mass=PDGLibrary::Instance()->Find(11)->Mass();
  std::ifstream in(argv[1]);std::ofstream out(argv[2]);out<<std::setprecision(17);
  out<<"{\"mass\":"<<mass<<",\"alpha\":"<<constants::kAem<<",\"GeV2_to_nb\":"<<1/units::nb<<",\"legacy_cut\":"<<KPhaseSpace::GetQ2MinEM()<<"}\n";
  bool sum=argc==4 && std::string(argv[3])=="--sum";double totals[1]={0};
  double e,ep,c,scale,eb,weight;size_t n=0;double last_scale=-1,last_eb=-1;
  while(in>>e>>ep>>c>>scale>>eb>>weight) {
    if(scale!=last_scale || eb!=last_eb) {
    Registry r(alg->GetConfig());r.UnLock();r.InhibitItemLocks();
    r.Set("MEC-EM-XSecScale",scale);r.Set("RFG-NucRemovalE@Pdg=1000060120",eb);
    r.RestoreItemLocks();r.Lock();alg->Configure(r);
    last_scale=scale;last_eb=eb;
    }
    if(!sum)out<<"{\"E\":"<<e<<",\"Ep\":"<<ep<<",\"cosine\":"<<c<<",\"scale\":"<<scale<<",\"eb\":"<<eb<<",\"species\":[";
    for(int k=0;k<1;++k){
      std::unique_ptr<Interaction> state(Interaction::MECEM(1000060120,11,e));
      state->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,std::sqrt(e*e-mass*mass),e));
      state->KinePtr()->SetKV(kKVTl,ep-mass);state->KinePtr()->SetKV(kKVctl,c);
      double v=x->XSec(state.get(),kPSTlctl)/units::nb;
      if(!std::isfinite(v))throw std::runtime_error("Nonfinite MEC reference");
      totals[k]+=weight*v;
      if(!sum){if(k)out<<',';out<<v;}
    }
    if(!sum)out<<"]}\n";
    if(++n%1000==0){out.flush();std::cout<<"Completed "<<n<<" MEC points\n"<<std::flush;}
  }
  if(sum)out<<"{\"count\":"<<n<<",\"integral_nb\":["<<totals[0]<<"]}\n";
  if(!in.eof()||!out)throw std::runtime_error("Input/output error");
  std::cout<<"Completed "<<n<<" MEC points\n";
  return 0;
} catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 2;}
