// Development-only oracle, calling unmodified native free COM/total code.
// Native model authorship: GENIE Collaboration, C. Andreopoulos, S. Gardiner.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <TLorentzVector.h>
#include <Math/IntegratorMultiDim.h>
#include "catalogue_json.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/QuasiElastic/XSection/QELUtils.h"
#include "Physics/QuasiElastic/XSection/NewQELXSec.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char **argv) try {
 if(argc<4)throw std::runtime_error("usage: free_weak_com INPUT OUTPUT TOLERANCE [KEY=DOUBLE ...]");
 if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient reference override");
 unsetenv("GXMLPATH");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 const double tolerance=std::stod(argv[3]);if(tolerance>0)tunable->Set("gsl-relative-tolerance",tolerance);
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");tunable->Set(s.substr(0,eq),std::stod(s.substr(eq+1)));}
 tunable->RestoreItemLocks();tunable->Lock();
 auto *alg=AlgFactory::Instance()->GetAlgorithm("genie::LwlynSmithQELCCPXSec","Dipole");
 auto *xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing XSec model");
 auto *nuclear=dynamic_cast<const NuclearModelI*>(alg->SubAlg("IntegralNuclearModel"));if(!nuclear)throw std::runtime_error("Missing integration nuclear model");
 nuclear->SetMomentum3(TVector3(0,0,0));nuclear->SetRemovalEnergy(0.);
 std::ofstream out(argv[2]);std::ifstream in(argv[1]);out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"config\":"<<quote(alg->Id().Config())<<",\"tune\":\"G21_11a_00_000\",\"registry\":";registry(out,alg->GetConfig());
 auto *fa=alg->SubAlg("FormFactorsAlg");out<<",\"ff_registry\":";registry(out,fa->GetConfig());out<<",\"elastic_registry\":";registry(out,fa->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,fa->SubAlg("AxialFormFactorModel")->GetConfig());
 out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"GF\":"<<constants::kGF<<",\"pion_mass\":"<<constants::kPionMass<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t n=0;n<_dyld_image_count();++n){if(n)out<<',';out<<quote(_dyld_get_image_name(n));}
#endif
 out<<"]}\n";
 int probe,total;double energy,cosine,phi;size_t n=0;
 while(in>>probe>>energy>>cosine>>phi>>total){
  if(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16)throw std::runtime_error("Unsupported probe");
  if(!std::isfinite(energy)||energy<=0||!std::isfinite(cosine)||cosine<-1||cosine>1||!std::isfinite(phi))throw std::runtime_error("Invalid kinematics");
  const int hit=probe>0?2112:2212;const int target=hit==2212?1000010010:1000000010;
  std::unique_ptr<Interaction> state(Interaction::QELCC(target,hit,probe,energy));state->SetBit(kIAssumeFreeNucleon);state->KinePtr()->SetQ2(0.);
  double binding=0.;double value=0.;
  if(total==1)value=xs->Integral(state.get());
  else if(total==2){
   // Explicit development reference: native COM integrand and native Q2Lim,
   // with the cut sliver split before integration. NewQELXSec::Integral's
   // unpartitioned domain is separately retained as mode 1.
   const double mi=PDGLibrary::Instance()->Find(hit)->Mass(),mf=state->RecoilNucleon()->Mass(),ml=state->FSPrimLepton()->Mass();
   const double s=mi*mi+2*mi*energy,root=std::sqrt(s),el=(s-mf*mf+ml*ml)/(2*root),p2=el*el-ml*ml;
   const auto limits=state->PhaseSpace().Q2Lim();
   if(root>mf+ml&&p2>0&&limits.min>=0&&limits.max>limits.min){
    const double a=2*energy*mi*el/root-ml*ml,b=2*energy*mi*std::sqrt(p2)/root;
    const double cmin=std::max(-1.,(a-limits.max)/b),cmax=std::min(1.,(a-limits.min)/b);
    if(cmax>cmin){
     utils::gsl::FullQELdXSec fn(xs,state.get(),kOnShell,0.);
     ROOT::Math::IntegratorMultiDim integrator(fn,ROOT::Math::IntegrationMultiDim::kADAPTIVE,1e-26,tolerance>0?tolerance:1e-10,500000);
     const double lower[2]={cmin,0.},upper[2]={cmax,2*constants::kPi};value=integrator.Integral(lower,upper);
     if(integrator.Status()!=0)throw std::runtime_error("Split native COM integrator failed");
    }
   }
  }
  else if(total==0)value=utils::ComputeFullQELPXSec(state.get(),nuclear,xs,cosine,phi,binding,kOnShell,0.,true);
  else throw std::runtime_error("Unknown native total mode");
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite native value");
  out<<"{\"hit\":"<<hit<<",\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"cosine\":"<<cosine<<",\"phi\":"<<phi<<",\"native_mode\":"<<total<<",\"value\":"<<value;
  if(!total)out<<",\"q2\":"<<state->Kine().Q2()<<",\"lepton_energy\":"<<state->Kine().FSLeptonP4().E();
  out<<"}\n";
  if(++n%1000==0){out.flush();std::cout<<"Free COM progress "<<n<<" points\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");
 std::cout<<"Free COM completed "<<n<<" points\n";
 return 0;
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
