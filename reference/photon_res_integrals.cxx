// Independent adaptive finite-chart projection of ordinary PhotonRESPXSec.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <Math/Integrator.h>
#include <Math/Functor.h>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/HELepton/XSection/PhotonStrucFunc.h"
#include "Physics/HELepton/XSection/Born.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc<5)throw std::runtime_error("usage: photon_res_integrals Default INPUT OUTPUT PhotonSFDir=PATH [KEY=VALUE]");
 std::string mode=argv[1];if(mode!="Default")throw std::runtime_error("Unknown observer mode");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 std::string dir;std::map<std::string,double> overrides;
 for(int i=4;i<argc;++i){std::string token=argv[i];auto pos=token.find('=');if(pos==std::string::npos)throw std::runtime_error("Malformed override");auto key=token.substr(0,pos),value=token.substr(pos+1);if(key=="PhotonSFDir"){if(!dir.empty())throw std::runtime_error("Duplicate asset directory");dir=std::filesystem::canonical(value).string();continue;}if(key!="Xsec-Wmin"&&key!="Q2Grid-Min"&&key!="XGrid-Min")throw std::runtime_error("Unsupported override");size_t used=0;double v=std::stod(value,&used);if(used!=value.size()||!std::isfinite(v)||(key=="Xsec-Wmin"?v<0:v<=0)||(key=="XGrid-Min"&&v>1)||overrides.count(key))throw std::runtime_error("Invalid/duplicate numeric override");overrides[key]=v;}
 if(dir.empty())throw std::runtime_error("Explicit asset directory required");
 std::vector<std::string> assets;std::map<std::pair<int,int>,std::vector<double>> sfknots;
 for(int hit:{2212,2112})for(int probe:{12,-12,14,-14,16,-16}){
  std::string path=dir+"/PhotonSF_hitnuc"+std::to_string(hit)+"_hitlep"+std::to_string(probe)+".dat";std::ifstream stream(path);if(!stream)throw std::runtime_error("Missing SF asset");double x,y,previous=0;int n=0;std::string line;while(std::getline(stream,line)){std::istringstream row(line);row>>std::ws;if(row.eof())continue;std::string extra;if(!(row>>x>>y)||(row>>extra)||!std::isfinite(x)||!std::isfinite(y)||x<=previous||x>1)throw std::runtime_error("Invalid SF table row: exactly two finite columns required");previous=x;sfknots[{hit,probe}].push_back(x);++n;}if(!stream.eof()||n<5)throw std::runtime_error("Malformed/incomplete SF table");assets.push_back(path);
 }
 if(setenv("PHOTON_SF_DATA_PATH",dir.c_str(),1))throw std::runtime_error("Cannot bind native SF directory");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("GHE19_00b_00_000");run->SetEventGeneratorList("HEDIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=genie::AlgConfigPool::Instance()->FindRegistry("genie::PhotonRESPXSec","Default");if(!reg)throw std::runtime_error("Missing registry");
 for(auto [key,value]:overrides){reg->UnLock();reg->InhibitItemLocks();reg->Set(key,value);reg->RestoreItemLocks();reg->Lock();}
 auto*alg=genie::AlgFactory::Instance()->GetAlgorithm("genie::PhotonRESPXSec","Default");auto*xs=dynamic_cast<const genie::XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Native factory unavailable");
 auto*sf=genie::PhotonStrucFunc::Instance();genie::Born helper;
 std::ifstream input(argv[2]);std::ofstream out(argv[3]);if(!input||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 using namespace genie::constants;
 out<<",\"born_constants\":["<<kGF<<','<<kMw<<','<<kMz<<','<<genie::PDGLibrary::Instance()->Find(-24)->Width()<<','<<genie::PDGLibrary::Instance()->Find(23)->Width()<<"],\"sf_directory\":"<<quote(dir)<<",\"sf_assets\":[";for(size_t i=0;i<assets.size();++i){if(i)out<<',';out<<quote(assets[i]);}out<<"],\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","PhotonRESPXSec.xml","HELeptonXSec.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(genie::utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";size_t count=0;
 std::string request;
 while(std::getline(input,request)){
  std::istringstream row(request);row>>std::ws;if(row.eof())continue;
  int target,hit,probe,final,free,cap;double energy,alo,ahi,blo,bhi,tolerance;std::string extra;
  if(!(row>>target>>hit>>probe>>final>>energy>>alo>>ahi>>blo>>bhi>>free>>tolerance>>cap)||(row>>extra))throw std::runtime_error("Exactly twelve finite-bin fields required");
  const int A=(target/10)%1000,Z=(target/10000)%1000;
  if(target/100000000!=10||A<=0||Z<0||Z>A||!genie::PDGLibrary::Instance()->Find(target)||(hit!=2212&&hit!=2112))throw std::runtime_error("Explicit available ion/physical hit required");
  if((std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||(std::abs(final)!=11&&std::abs(final)!=13&&std::abs(final)!=15&&std::abs(final)!=211)||!genie::PDGLibrary::Instance()->Find(final))throw std::runtime_error("Unrepresented lepton/final tag");
  for(double v:{energy,alo,ahi,blo,bhi,tolerance})if(!std::isfinite(v))throw std::runtime_error("Nonfinite finite-bin input");
  if(energy<=0||alo< -1||ahi>1||ahi<alo||blo<0||bhi>1||bhi<blo||(free!=0&&free!=1)||tolerance<=0||cap<100)throw std::runtime_error("Malformed finite-bin input");
  const double mass=genie::PDGLibrary::Instance()->Find(hit)->Mass();genie::InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(hit);init.TgtPtr()->SetHitNucP4(TLorentzVector(0,0,0,mass));genie::ProcessInfo proc(genie::kScPhotonResonance,genie::kIntWeakCC);genie::Interaction state(init,proc);state.ExclTagPtr()->SetFinalLepton(final);if(free)state.SetBit(genie::kIAssumeFreeNucleon);
  const double ml=state.FSPrimLepton()->Mass(),qmin=alg->GetConfig().GetDouble("Q2Grid-Min"),xmin=qmin/2/energy/mass,span=-std::log(xmin),s=helper.GetS(mass,energy);
  if(!std::isfinite(span)||span<=0||!std::isfinite(s))throw std::runtime_error("Unsupported chart arithmetic");
  double cut=alg->GetConfig().GetDouble("XGrid-Min");if(std::abs(final)==211){double wmin=alg->GetConfig().GetDouble("Xsec-Wmin");cut=std::max(cut,wmin*wmin/s);}
  double lo=std::max(blo,(std::log(cut)-std::log(xmin))/span),hi=bhi;
  double value=0,error=0,max_inner_error=0;int evaluations=0,inner_calls=0,outer_status=0,inner_status=0,panels=0;
  if(hi>lo&&ahi>alo){
   double low_sr=std::exp(std::log(xmin)+span*lo)*s;
   if(!std::isfinite(low_sr)||low_sr<=mass*mass||low_sr<=ml*ml)throw std::runtime_error("Unsupported native pole/mass-branch bin");
   std::vector<double> edges={lo,hi};
   for(double x:sfknots.at({hit,probe})){double b=(std::log(x)-std::log(xmin))/span;if(b>lo&&b<hi)edges.push_back(b);}
   const double mw=genie::constants::kMw,gw=genie::PDGLibrary::Instance()->Find(-24)->Width();
   for(double k:{-32.,-8.,-2.,0.,2.,8.,32.}){double sr=mw*mw+k*mw*gw;if(sr>0){double b=(std::log(sr/s)-std::log(xmin))/span;if(b>lo&&b<hi)edges.push_back(b);}}
   std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
   ROOT::Math::Functor1D outer([&](double b){
    state.KinePtr()->SetKV(genie::kKVn2,b);
    ROOT::Math::Functor1D inner([&](double a){
     if(++evaluations>cap)throw std::runtime_error("Explicit native evaluation cap exceeded");state.KinePtr()->SetKV(genie::kKVn1,a);double v=xs->XSec(&state,genie::kPSn1n2fE);if(!std::isfinite(v)||v<0)throw std::runtime_error("Nonfinite/signed native density");
     if(evaluations%100000==0)std::cout<<"PhotonRES adaptive native densities "<<evaluations<<'\n'<<std::flush;
     return v*1e12;
    });
    ROOT::Math::Integrator ig(inner,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,tolerance/10,10000);double v=ig.Integral(alo,ahi),er=ig.Error();if(!std::isfinite(v)||!std::isfinite(er)||er<0)throw std::runtime_error("Invalid inner adaptive result");inner_status=std::max(inner_status,ig.Status());if(v!=0)max_inner_error=std::max(max_inner_error,er/std::abs(v));++inner_calls;return v;
   });
   for(size_t j=1;j<edges.size();++j){ROOT::Math::Integrator ig(outer,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-18,tolerance,10000);double v=ig.Integral(edges[j-1],edges[j]),er=ig.Error();if(!std::isfinite(v)||!std::isfinite(er)||er<0)throw std::runtime_error("Invalid outer adaptive result");value+=v/1e12;error+=er/1e12;outer_status=std::max(outer_status,ig.Status());++panels;}
  }
  out<<"{\"value\":"<<value<<",\"estimated_outer_error\":"<<error<<",\"max_inner_scaled_error\":"<<max_inner_error<<",\"outer_status\":"<<outer_status<<",\"inner_status\":"<<inner_status<<",\"evaluations\":"<<evaluations<<",\"inner_calls\":"<<inner_calls<<",\"panels\":"<<panels<<",\"hit_mass\":"<<mass<<",\"outgoing_mass\":"<<ml<<",\"lower_n2\":"<<lo<<",\"upper_n2\":"<<hi<<",\"Z\":"<<Z<<",\"N\":"<<A-Z<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<"}\n";
  out.flush();std::cout<<"PhotonRES adaptive completed "<<++count<<" bins, evaluations "<<evaluations<<'\n'<<std::flush;
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"PhotonRES observer complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
