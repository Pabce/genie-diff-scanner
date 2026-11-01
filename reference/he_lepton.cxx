// Ordinary factory GLRES/HENuEl density observer; native owns all physics.
#include <cmath>
#include <fstream>
#include <iostream>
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
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: he_lepton MODEL INPUT OUTPUT [Xsec-Wmin=VALUE]");
 std::string model=argv[1];if(model!="GLRESPXSec"&&model!="HENuElPXSec")throw std::runtime_error("Explicit model required");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("GHE19_00b_00_000");run->SetEventGeneratorList("HEDIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=genie::AlgConfigPool::Instance()->FindRegistry("genie::"+model,"Default");if(!reg)throw std::runtime_error("Missing native registry");
 for(int i=4;i<argc;++i){std::string token=argv[i];auto eq=token.find('=');if(eq==std::string::npos||model!="GLRESPXSec"||token.substr(0,eq)!="Xsec-Wmin")throw std::runtime_error("Unsupported override");double v=std::stod(token.substr(eq+1));if(!std::isfinite(v)||v<0)throw std::runtime_error("Invalid Wmin");reg->UnLock();reg->InhibitItemLocks();reg->Set("Xsec-Wmin",v);reg->RestoreItemLocks();reg->Lock();}
 auto*alg=genie::AlgFactory::Instance()->GetAlgorithm("genie::"+model,"Default");auto*xs=dynamic_cast<const genie::XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Native factory unavailable");
 std::ifstream input(argv[2]);std::ofstream out(argv[3]);if(!input||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"constants\":["<<genie::constants::kGF<<','<<genie::constants::kMw<<','<<genie::constants::kMz<<','<<genie::PDGLibrary::Instance()->Find(-24)->Width()<<','<<genie::PDGLibrary::Instance()->Find(23)->Width()<<"],\"electron_mass\":"<<genie::constants::kElectronMass<<",\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","GLRESPXSec.xml","HENuElPXSec.xml","HELeptonXSec.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(genie::utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,probe,current,final,free;double energy,n1,n2;size_t count=0;
 while(input>>target>>probe>>current>>final>>energy>>n1>>n2>>free){
  if(current!=1&&current!=2)throw std::runtime_error("Explicit weak current required");
  genie::InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(0);genie::ProcessInfo proc(genie::kScGlashowResonance,current==1?genie::kIntWeakCC:genie::kIntWeakNC);genie::Interaction state(init,proc);state.ExclTagPtr()->SetFinalLepton(final);state.KinePtr()->SetKV(genie::kKVn1,n1);state.KinePtr()->SetKV(genie::kKVn2,n2);if(free)state.SetBit(genie::kIAssumeFreeElectron);
  double value=xs->XSec(&state,genie::kPSn1n2fE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native density; preserve this diagnostic domain separately");
  out<<"{\"value\":"<<value<<",\"outgoing_mass\":"<<state.FSPrimLepton()->Mass()<<",\"Z\":"<<state.InitState().Tgt().Z()<<",\"N\":"<<state.InitState().Tgt().N()<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false")<<"}\n";
  if(++count%100==0){out.flush();std::cout<<"HELepton native progress "<<count<<'\n'<<std::flush;}
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"HELepton native complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
