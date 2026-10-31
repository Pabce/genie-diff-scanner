// Read-only linked GENIE map oracle; private access only inspects selection.
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include "Physics/NuclearState/NuclearModelI.h"
#define private public
#include "Physics/NuclearState/NuclearModelMap.h"
#undef private
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Registry/Registry.h"
#include "Framework/Interaction/Target.h"
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char **argv)try{
 using namespace genie;if(argc!=4)throw std::runtime_error("nuclear_map TUNE baseline|mixed-a|mixed-b OUTPUT");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");unsetenv("GXMLPATH");RunOpt::Instance()->SetTuneName(argv[1]);RunOpt::Instance()->BuildTune();
 auto *base=dynamic_cast<const NuclearModelMap*>(AlgFactory::Instance()->GetAlgorithm("genie::NuclearModelMap","Default"));if(!base)throw std::runtime_error("Missing native map");
 Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();std::string profile=argv[2];
 auto set=[&](std::string key,std::string alg,std::string config="Default"){cfg.Set(key,RgAlg("genie::"+alg,config));};
 if(profile=="mixed-a"){
  set("NuclearModel","FGMBodekRitchie");set("NuclearModel@Pdg=1000060120","SpectralFunc");set("NuclearModel@Pdg=1000060130","LocalFGM");set("NuclearModel@Pdg=1000080160","LocalFGM","Correlated");set("NuclearModel@Pdg=1000140280","EffectiveSF");set("NuclearModel@Pdg=1000260560","SpectralFunc1d");
 }else if(profile=="mixed-b"){
  set("NuclearModel","EffectiveSF");set("NuclearModel@Pdg=1000060120","SpectralFunc1d");set("NuclearModel@Pdg=1000060130","SpectralFunc");set("NuclearModel@Pdg=1000080160","LocalFGM");set("NuclearModel@Pdg=1000260540","SpectralFunc");set("NuclearModel@Pdg=1000260560","LocalFGM");
 }else if(profile!="baseline")throw std::runtime_error("Unknown profile");
 cfg.RestoreItemLocks();cfg.Lock();std::unique_ptr<NuclearModelMap> fresh;const NuclearModelMap *model=base;
 if(profile!="baseline"){fresh=std::make_unique<NuclearModelMap>();fresh->Configure(cfg);model=fresh.get();}
 std::ofstream out(argv[3]);out<<std::setprecision(17)<<"{\"map_registry\":";registry(out,model->GetConfig());out<<",\"global_fermi_table\":"<<(AlgConfigPool::Instance()->GlobalParameterList()->Exists("FermiMomentumTable")?quote(AlgConfigPool::Instance()->GlobalParameterList()->GetString("FermiMomentumTable")):"null")<<",\"rows\":[";bool first=true;
 for(auto az:{std::make_pair(4,2),{12,6},{13,6},{16,8},{28,14},{40,18},{54,26},{56,26}})for(int pdg:{2212,2112}){
  Target target(az.second,az.first,pdg);const auto *child=model->SelectModel(target);if(!first)out<<',';first=false;
  out<<"{\"a\":"<<az.first<<",\"z\":"<<az.second<<",\"neutron\":"<<(pdg==2112?"true":"false")<<",\"algorithm\":{\"name\":"<<quote(child->Id().Name())<<",\"config\":"<<quote(child->Id().Config())<<"},\"child_registry\":";registry(out,child->GetConfig());out<<",\"model_type\":"<<model->ModelType(target)<<",\"fermi\":"<<model->FermiMomentum(target,pdg)<<",\"local_fermi\":"<<model->LocalFermiMomentum(target,pdg,1.3)<<",\"points\":[";
  for(int i=0;i<14;++i){const double p=.025+.071*(i%7),w=i<7?-1.:.02+.003*(i%7);if(i)out<<',';out<<'['<<p<<','<<w<<','<<model->Prob(p,w,target,1.3)<<','<<child->Prob(p,w,target,1.3)<<']';}out<<"]}";
 }
 out<<"],\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write failed");std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
