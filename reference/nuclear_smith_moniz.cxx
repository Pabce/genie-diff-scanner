// Direct native Smith-Moniz density/utility observer. No source modifications,
// sampled nucleons, copied cross-section formula or skipped process checks.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Conventions/Constants.h"
#include "Physics/QuasiElastic/XSection/SmithMonizQELCCPXSec.h"
#include "Physics/QuasiElastic/XSection/SmithMonizUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream& out,double value){if(std::isfinite(value))out<<value;else out<<"null";}
int main(int argc,char**argv)try{
 if(argc<3)throw std::runtime_error("nuclear_smith_moniz INPUT NEW_OUTPUT [XML_KEY=VALUE ...]");
 if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=3;i<argc;++i){std::string arg=argv[i];auto eq=arg.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Malformed override");auto key=arg.substr(0,eq),value=arg.substr(eq+1);
  if(key=="FermiMomentumTable"){if(value!="Default"&&value!="SuSA")throw std::runtime_error("Unknown table name; native fallback forbidden in observer");tunable->Set(key,value);}
  else if(key=="RFG-UseParametrization"){if(value!="0"&&value!="1")throw std::runtime_error("Expected boolean0/1");tunable->Set(key,value=="1");}
  else{double x=std::stod(value);if(!std::isfinite(x))throw std::runtime_error("Nonfinite override");tunable->Set(key,x);}
 }
 tunable->RestoreItemLocks();tunable->Lock();
 auto *model=dynamic_cast<const SmithMonizQELCCPXSec*>(AlgFactory::Instance()->GetAlgorithm("genie::SmithMonizQELCCPXSec","Dipole"));
 if(!model)throw std::runtime_error("Smith-Moniz model unavailable");
 auto *utility=const_cast<SmithMonizUtils*>(dynamic_cast<const SmithMonizUtils*>(model->SubAlg("sm_utils_algo")));
 if(!utility)throw std::runtime_error("Resolved utility unavailable");
 const auto resolved_table=utility->GetConfig().GetString("FermiMomentumTable");
 if(resolved_table!="Default"&&resolved_table!="SuSA")throw std::runtime_error("Unqualified inherited Fermi table selector");
 const auto*ff=model->SubAlg("FormFactorsAlg");
 std::ofstream out(argv[2]);std::ifstream in(argv[1]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::SmithMonizQELCCPXSec/Dipole\",\"registry\":";registry(out,model->GetConfig());
 out<<",\"utility_registry\":";registry(out,utility->GetConfig());out<<",\"ff_registry\":";registry(out,ff->GetConfig());
 out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());
 out<<",\"gf\":"<<constants::kGF<<",\"mean_nucleon_mass\":"<<constants::kNucleonMass<<",\"w_mass\":"<<constants::kMw<<",\"pion_mass\":"<<constants::kPionMass<<",\"final_fermi_temperature\":0.01,\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int a,z,probe,dimension;double energy,q2,nu,p;unsigned count=0;
 while(in>>a>>z>>probe>>energy>>q2>>nu>>p>>dimension){
  if(a<4||z<1||z>=a||(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16)||(dimension!=2&&dimension!=3)||!std::isfinite(energy)||energy<=0||!std::isfinite(q2)||q2<=0||!std::isfinite(nu)||nu<0||!std::isfinite(p)||p<=0)throw std::runtime_error("Unsupported initial interior profile");
  const int hit=probe>0?2112:2212,final=probe>0?2212:2112,ion=1000000000+z*10000+a*10;
  std::unique_ptr<Interaction>s(Interaction::QELCC(ion,hit,probe,energy));s->KinePtr()->SetQ2(q2);s->KinePtr()->SetKV(kKVv,nu);s->KinePtr()->SetKV(kKVPn,p);
  utility->SetInteraction(s.get());const auto&target=s->InitState().Tgt();auto bounds=utility->kFQES_SM_lim(q2,nu);
  out<<"{\"a\":"<<a<<",\"z\":"<<z<<",\"probe\":"<<probe<<",\"hit\":"<<hit<<",\"energy\":"<<energy<<",\"q2\":"<<q2<<",\"nu\":"<<nu<<",\"momentum\":"<<p<<",\"dimension\":"<<dimension
     <<",\"initial_mass\":"<<target.HitNucMass()<<",\"final_mass\":"<<PDGLibrary::Instance()->Find(final)->Mass()<<",\"target_mass\":"<<target.Mass()<<",\"lepton_mass\":"<<s->FSPrimLepton()->Mass()
     <<",\"resolved_fermi_momentum\":"<<utility->GetFermiMomentum()<<",\"resolved_binding_energy\":"<<utility->GetBindingEnergy()<<",\"species_count\":"<<(hit==2212?target.Z():target.N())<<",\"momentum_bounds\":[";
  number(out,bounds.min);out<<',';number(out,bounds.max);out<<"],\"valid_process\":"<<(model->ValidProcess(s.get())?"true":"false")<<",\"value\":";
  number(out,model->XSec(s.get(),dimension==3?kPSQ2vpfE:kPSQ2vfE));out<<"}\n";out.flush();
  std::cout<<"Smith-Moniz direct row "<<++count<<" dimension "<<dimension<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");out.flush();std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
