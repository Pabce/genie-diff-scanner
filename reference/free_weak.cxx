// Development-only free weak oracle: calls pinned native models unchanged.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Physics/QuasiElastic/XSection/QELFormFactorsModelI.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char **argv) try {
 if(argc<7)throw std::runtime_error("usage: free_weak TUNE ALGORITHM CONFIG CC|NC INPUT OUTPUT [KEY=DOUBLE ...]");
 if(std::ifstream(argv[6]).good())throw std::runtime_error("Output exists");
 const bool cc=std::string(argv[4])=="CC";
 if(!cc&&std::string(argv[4])!="NC")throw std::runtime_error("Unknown current");
 auto *run=RunOpt::Instance();run->SetTuneName(argv[1]);run->SetEventGeneratorList(cc?"CCQE":"NCEL");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=7;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");tunable->Set(s.substr(0,eq),std::stod(s.substr(eq+1)));}
 tunable->RestoreItemLocks();tunable->Lock();
 auto *alg=AlgFactory::Instance()->GetAlgorithm(argv[2],argv[3]);auto *xs=dynamic_cast<const XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Missing XSec model");
 std::ofstream out(argv[6]);std::ifstream in(argv[5]);out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"config\":"<<quote(alg->Id().Config())<<",\"tune\":"<<quote(argv[1])<<",\"registry\":";registry(out,alg->GetConfig());
 const QELFormFactorsModelI* ff=nullptr;
 if(cc){auto *fa=alg->SubAlg("FormFactorsAlg");ff=dynamic_cast<const QELFormFactorsModelI*>(fa);out<<",\"ff_registry\":";registry(out,fa->GetConfig());out<<",\"elastic_registry\":";registry(out,fa->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,fa->SubAlg("AxialFormFactorModel")->GetConfig());}
 out<<",\"masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"GF\":"<<constants::kGF<<",\"pion_mass\":"<<constants::kPionMass<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t n=0;n<_dyld_image_count();++n){if(n)out<<',';out<<quote(_dyld_get_image_name(n));}
#endif
 out<<"]}\n";
 int hit,probe,total;double energy,q2;size_t n=0;
 while(in>>hit>>probe>>energy>>q2>>total){
  if((hit!=2212&&hit!=2112)||(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16))throw std::runtime_error("Unsupported target/probe");
  int target=hit==2212?1000010010:1000000010;
  std::unique_ptr<Interaction> state(cc?Interaction::QELCC(target,hit,probe,energy):Interaction::QELNC(target,hit,probe,energy));
  state->KinePtr()->SetQ2(q2);
  if(!state->InitState().Tgt().IsValidNucleus())throw std::runtime_error("Invalid target");
  const double value=total?xs->Integral(state.get()):xs->XSec(state.get(),kPSQ2fE);
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite native value");
  out<<"{\"hit\":"<<hit<<",\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"q2\":"<<q2<<",\"native_total\":"<<(total?"true":"false")<<",\"value\":"<<value;
  if(ff&&!total)out<<",\"form_factors\":["<<ff->F1V(state.get())<<','<<ff->xiF2V(state.get())<<','<<ff->FA(state.get())<<','<<ff->Fp(state.get())<<']';
  out<<"}\n";
  if(++n%1000==0){out.flush();std::cout<<"Free weak native progress "<<n<<" points\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");
 std::cout<<"Free weak completed "<<n<<" points\n";
 return 0;
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
