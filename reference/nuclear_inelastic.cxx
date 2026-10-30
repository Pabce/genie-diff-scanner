// Development oracle: compile the unmodified scanner in this translation unit.
// All binding, veto and Jacobian operations below are scanner functions.
#include "xsec_scan.cxx"
#include "Framework/ParticleData/BaryonResUtils.h"

int main(int argc,char **argv) try {
  using namespace genie;
  using namespace xsec_scan;
  if(argc>1 && std::string(argv[1])=="scan") return run_cli(argc-1,argv+1);
  if(argc>1 && std::string(argv[1])=="scan-direct") {
    RunOpt::Instance()->EnableBareXSecPreCalc(false);return run_cli(argc-1,argv+1);
  }
  if(argc<4) throw std::runtime_error("nuclear_inelastic states|fold|measure INPUT OUTPUT [KEY=VALUE ...]");
  std::string mode=argv[1];const bool cached=mode.find("-cached")!=std::string::npos;
  if(cached)mode=mode.substr(0,mode.find("-cached"));
  if(std::ifstream(argv[3]).good()) throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("EM");
  run->EnableBareXSecPreCalc(cached);run->BuildTune();
  KPhaseSpaceCuts::Instance()->SetQ2MinOverride(.02);
  auto *tune=AlgConfigPool::Instance()->CommonList("Param","Tunable");
  tune->UnLock();tune->InhibitItemLocks();
  for(int j=4;j<argc;++j){std::string s(argv[j]);auto k=s.find('=');
    if(k==std::string::npos)throw std::runtime_error("Expected KEY=VALUE");
    const auto key=s.substr(0,k); const double v=std::stod(s.substr(k+1));
    if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");
    if(key=="NUCL-R0") {
      auto *nucl=AlgConfigPool::Instance()->CommonList("Param","NUCL");
      if(!nucl)throw std::runtime_error("Missing NUCL registry");
      nucl->UnLock();nucl->InhibitItemLocks();nucl->Set(key,v);
      nucl->RestoreItemLocks();nucl->Lock();
    } else tune->Set(key,v);
  }
  tune->RestoreItemLocks();tune->Lock();
  auto *fac=AlgFactory::Instance();
  auto *res=dynamic_cast<const XSecAlgorithmI*>(fac->GetAlgorithm("genie::BergerSehgalRESPXSec2014","EM-NoPauliBlock"));
  auto *dis=dynamic_cast<const XSecAlgorithmI*>(fac->GetAlgorithm("genie::KNOTunedQPMDISPXSec","Default"));
  if(!res||!dis)throw std::runtime_error("Missing models");
  std::ifstream in(argv[2]);std::ofstream out(argv[3]);out<<std::setprecision(17);
  std::unique_ptr<Interaction> seed(Interaction::RESEM(1000060120,2212,11,2.));
  const auto cfg=qel_fold_config(*seed);
  out<<"{\"target_mass\":"<<seed->InitState().Tgt().Mass()<<",\"remnant_masses\":["
     <<PDGLibrary::Instance()->Find(1000050110)->Mass()<<','<<PDGLibrary::Instance()->Find(1000060110)->Mass()
     <<"],\"hbarc\":"<<1/units::fermi<<",\"r0\":"<<cfg.nucl_r0
     <<",\"keep_on_shell\":"<<cfg.fermi_keep_on_shell<<",\"momentum_dependent_removal\":"<<cfg.fermi_momentum_dependent_ermv
     <<",\"nuclear_model\":\""<<cfg.nucl_model->Id().Key()<<"\"}\n";
  Options opt;opt.auto_fold=true; opt.auto_initial_state_fold=true;
  const std::vector<Var> dims={Var::Eprime,Var::CosThetaL};
  double e,ep,co,px,py,pz;int n,count=0;
  if(mode=="measure") {
    double radius,p;
    while(in>>radius>>p){
      out<<"{\"r\":"<<radius<<",\"p\":"<<p<<",\"rho\":"<<utils::nuclear::Density(radius,12)
         <<",\"prob\":"<<cfg.nucl_model->Prob(p,-1,seed->InitState().Tgt(),radius)<<"}\n";
    }
  } else while(in>>e>>ep>>co) {
    const std::map<Var,double> values={{Var::E,e},{Var::Eprime,ep},{Var::CosThetaL,co}};
    auto state=[&](int species,const TVector3 &v) {
      std::unique_ptr<Interaction> ri(Interaction::RESEM(1000060120,species?2112:2212,11,e));
      std::unique_ptr<Interaction> di(Interaction::DISEM(1000060120,species?2112:2212,11,e));
      if(!qel_bind_old_fermi_mover(ri.get(),cfg,v,.025)||!qel_bind_old_fermi_mover(di.get(),cfg,v,.025))throw std::runtime_error("Binding failed");
      const double jr=prepare_folded_state(*ri,values,dims,opt),jd=prepare_folded_state(*di,values,dims,opt);
      double rr=0,dd=0;
      if(jr>0)for(int r=0;r<18;++r){ri->ExclTagPtr()->SetResonance(static_cast<Resonance_t>(r));rr+=res->XSec(ri.get(),kPSWQ2fE)*jr/units::nb;}
      if(jd>0)dd=dis->XSec(di.get(),kPSWQ2fE)*jd/units::nb;
      if(!std::isfinite(rr)||!std::isfinite(dd))throw std::runtime_error("Nonfinite result");
      return std::array<double,2>{rr,dd};
    };
    if(mode=="states") {
      if(!(in>>px>>py>>pz>>n))throw std::runtime_error("Malformed state");
      const auto v=state(n,TVector3(px,py,pz));out<<"{\"res\":"<<v[0]<<",\"dis\":"<<v[1]<<"}\n";
    } else if(mode=="fold") {
      int samples,nr,np;if(!(in>>samples>>nr>>np))throw std::runtime_error("Malformed fold");
      opt.initial_state_fold_samples=samples;opt.qel_fold_nr=nr;opt.qel_fold_np=np;
      double rr=0,dd=0;
      for(int species=0;species<2;++species){
        std::unique_ptr<Interaction> i(Interaction::RESEM(1000060120,species?2112:2212,11,e));
        const auto &mom=cached_initial_state_fold_momenta(*i,cfg,opt);
        for(std::size_t j=0;j<mom.size();++j){const auto v=state(species,mom[j]);rr+=v[0]/samples;dd+=v[1]/samples;
          if(j && j%8192==0){out.flush();std::cout<<"Point "<<count<<" species "<<species<<" "<<j<<"/"<<samples<<std::endl;}
        }
      }
      out<<"{\"res\":"<<rr<<",\"dis\":"<<dd<<"}\n";
    } else throw std::runtime_error("Unknown mode");
    ++count;if(count%100==0){out.flush();std::cout<<"Completed "<<count<<" points"<<std::endl;}
  }
  if(!in.eof()||!out)throw std::runtime_error("Input/output error");
  out.flush();std::cout<<"Completed "<<count<<" points"<<std::endl;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 2;}
