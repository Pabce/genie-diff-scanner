// Development-only domain oracle. Calls installed GENIE, without changing it.
#define main runtime_export_unused_main
#include "export_genie_runtime.cxx"
#undef main
#include <memory>
#include "Physics/Hadronization/AGKYLowW2019.h"
#include "TH1D.h"

// Test-only access to the actual private method via explicit instantiation.
// This changes neither GENIE headers nor its compiled implementation/ABI.
struct MultiplicityAccess {
  using type=TH1D* (genie::AGKYLowW2019::*)(const genie::Interaction*,Option_t*) const;
  friend type method(MultiplicityAccess);
};
template<class Tag,typename Tag::type Member> struct PrivateMethod {
  friend typename Tag::type method(Tag){return Member;}
};
template struct PrivateMethod<MultiplicityAccess,&genie::AGKYLowW2019::MultiplicityProb>;

int main(int argc,char **argv) try {
  if(argc<3)throw std::runtime_error("usage: kno_domain INPUT OUTPUT [KEY=VALUE ...]");
  if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
  auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("EM");
  run->BuildTune();
  auto *tune=AlgConfigPool::Instance()->CommonList("Param","Tunable");
  tune->UnLock();tune->InhibitItemLocks();
  for(int j=3;j<argc;++j){std::string s(argv[j]);auto k=s.find('=');
    if(k==std::string::npos)throw std::runtime_error("Expected KEY=VALUE");
    double v=std::stod(s.substr(k+1));if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");
    tune->Set(s.substr(0,k),v);
  }
  tune->RestoreItemLocks();tune->Lock();
  auto *model=dynamic_cast<const genie::AGKYLowW2019*>(AlgFactory::Instance()->GetAlgorithm("genie::AGKYLowW2019","Default"));
  if(!model)throw std::runtime_error("Missing native AGKY");
  std::ifstream in(argv[1]);std::ofstream out(argv[2]);out<<std::setprecision(17);
  double w;int species,count=0;
  while(in>>w>>species){
    if(!std::isfinite(w)||(species!=0&&species!=1))throw std::runtime_error("Invalid point");
    std::unique_ptr<Interaction> interaction(Interaction::DISEM(1000060120,species?2112:2212,11,10.));
    interaction->KinePtr()->SetW(w);
    std::unique_ptr<TH1D> hist((model->*method(MultiplicityAccess{}))(interaction.get(),"+LowMultSuppr"));
    bool finite=bool(hist);double integral=hist?hist->Integral("width"):0;
    if(hist)for(int i=1;i<=hist->GetNbinsX();++i)finite&=std::isfinite(hist->GetBinContent(i))&&hist->GetBinContent(i)>=0;
    out<<"{\"W\":"<<w<<",\"species\":"<<species<<",\"finite\":"<<(finite?"true":"false")<<",\"integral\":";
    if(std::isfinite(integral))out<<integral;else out<<"null";
    out<<"}\n";
    if(++count%200==0){out.flush();std::cout<<"Completed "<<count<<" KNO points\n"<<std::flush;}
  }
  if(!in.eof()||!out)throw std::runtime_error("Input/output error");
  out.flush();std::cout<<"Completed "<<count<<" KNO points\n"<<std::flush;std::_Exit(0);
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';std::_Exit(2);}
