// Development-only elementary EM oracle; no nuclear folding or event sampling.
#define main runtime_export_unused_main
#include "export_genie_runtime.cxx"
#undef main
#include <memory>
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Physics/DeepInelastic/XSection/DISStructureFuncModelI.h"

int main(int argc,char **argv) try {
  if(argc<3)throw std::runtime_error("usage: res_dis INPUT OUTPUT [KEY=VALUE ...]");
  if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("EM");
  run->EnableBareXSecPreCalc(false);run->BuildTune();
  KPhaseSpaceCuts::Instance()->SetQ2MinOverride(0.02);
  auto *tune=AlgConfigPool::Instance()->CommonList("Param","Tunable");
  tune->UnLock();tune->InhibitItemLocks();
  std::map<std::string,double> overrides;
  for(int j=3;j<argc;++j){std::string s(argv[j]);auto k=s.find('=');
    if(k==std::string::npos)throw std::runtime_error("Expected KEY=VALUE");
    double value=std::stod(s.substr(k+1));
    if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");
    overrides[s.substr(0,k)]=value;tune->Set(s.substr(0,k),value);
  }
  tune->RestoreItemLocks();tune->Lock();
  auto *fac=AlgFactory::Instance();
  auto *res=dynamic_cast<const XSecAlgorithmI*>(fac->GetAlgorithm("genie::BergerSehgalRESPXSec2014","EM-NoPauliBlock"));
  auto *dis=dynamic_cast<const XSecAlgorithmI*>(fac->GetAlgorithm("genie::KNOTunedQPMDISPXSec","Default"));
  if(!res||!dis)throw std::runtime_error("Missing algorithm");
  double me=PDGLibrary::Instance()->Find(11)->Mass();
  std::ifstream in(argv[1]);std::ofstream out(argv[2]);out<<std::setprecision(17);
  out<<"{\"electron_mass\":"<<me<<",\"nucleon_masses\":["<<PDGLibrary::Instance()->Find(2212)->Mass()<<','<<PDGLibrary::Instance()->Find(2112)->Mass()<<"],\"resonances\":[";
  for(int r=0;r<18;++r){auto id=static_cast<Resonance_t>(r);if(r)out<<',';
    out<<"{\"name\":"<<quote(utils::res::AsString(id))<<",\"mass\":"<<utils::res::Mass(id)<<",\"width\":"<<utils::res::Width(id)<<",\"index\":"<<utils::res::ResonanceIndex(id)<<",\"L\":"<<utils::res::OrbitalAngularMom(id)<<",\"norm\":"<<utils::res::BWNorm(id,overrides.count("MaxNWidthForN0Res")?overrides.at("MaxNWidthForN0Res"):6.,overrides.count("MaxNWidthForN2Res")?overrides.at("MaxNWidthForN2Res"):2.,overrides.count("MaxNWidthForGNRes")?overrides.at("MaxNWidthForGNRes"):4.)<<'}';}
  out<<"]}\n";double e,w,q2;int n=0;
  while(in>>e>>w>>q2){
    out<<"{\"E\":"<<e<<",\"W\":"<<w<<",\"Q2\":"<<q2<<",\"res\":[";
    double dv[2]; double sfv[2][3];
    for(int s=0;s<2;++s){int nuc=s?2112:2212;
      auto init=[&](Interaction *i){
        i->InitStatePtr()->SetProbeP4(TLorentzVector(0,0,std::sqrt(e*e-me*me),e));
        double m=i->InitState().Tgt().HitNucMass();double v=(w*w-m*m+q2)/(2*m);
        i->KinePtr()->SetW(w);i->KinePtr()->SetQ2(q2);i->KinePtr()->Setx(q2/(2*m*v));i->KinePtr()->Sety(v/e);
        i->SetBit(kINoNuclearCorrection); // isolate elementary kernels; retain process/kinematic checks
      };
      if(s)out<<',';out<<'[';
      for(int r=0;r<18;++r){std::unique_ptr<Interaction> i(Interaction::RESEM(1000060120,nuc,11,e));init(i.get());i->ExclTagPtr()->SetResonance(static_cast<Resonance_t>(r));
        double v=res->XSec(i.get(),kPSWQ2fE)/(6*units::nb);if(!std::isfinite(v))throw std::runtime_error("Nonfinite RES");if(r)out<<',';out<<v;
      }out<<']';
      std::unique_ptr<Interaction> i(Interaction::DISEM(1000060120,nuc,11,e));init(i.get());dv[s]=dis->XSec(i.get(),kPSWQ2fE)/(6*units::nb);
      auto *sf=dynamic_cast<const DISStructureFuncModelI*>(fac->GetAlgorithm("genie::BYStrucFunc","Default"));
      sf->Calculate(i.get()); sfv[s][0]=sf->F1();sfv[s][1]=sf->F2();sfv[s][2]=sf->F5();
      if(!std::isfinite(dv[s]))throw std::runtime_error("Nonfinite DIS");
    }
    out<<"],\"dis\":["<<dv[0]<<','<<dv[1]<<"],\"sf\":[["<<sfv[0][0]<<','<<sfv[0][1]<<','<<sfv[0][2]<<"],["<<sfv[1][0]<<','<<sfv[1][1]<<','<<sfv[1][2]<<"]]}\n";
    if(++n%100==0){out.flush();std::cout<<"Completed "<<n<<" RES/DIS points\n"<<std::flush;}
  }
  if(!in.eof()||!out)throw std::runtime_error("Input/output error");
  out.flush();std::cout<<"Completed "<<n<<" RES/DIS points\n"<<std::flush;
  // All computations and streams are checked above. This runtime crashes in
  // process teardown after large scans; avoid unrelated ROOT singleton cleanup.
  std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
