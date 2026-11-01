// Explicit optional-library availability probe; does not configure physics.
#include <fstream>
#include <iostream>
#include <vector>
#include <TClass.h>
#include <TClassTable.h>
#include <TSystem.h>
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc!=5||std::ifstream(argv[1]).good())throw std::runtime_error("optional_dictionaries NEW_OUTPUT BDM_LIBRARY DNU_LIBRARY EVTLIB_LIBRARY");
 std::vector<std::string>names={"genie::AhrensDMELPXSec","genie::QPMDMDISPXSec","genie::DMElectronPXSec","genie::DMELXSec","genie::DMDISXSec","genie::DMElectronXSec","genie::QPMDMDISStrucFuncBase","genie::DMBYStrucFunc","genie::COHDNuXSec","genie::BertuzzoDNuCOHPXSec","genie::EngelFormFactor","genie::evtlib::EvtLibPXSec"};
 std::vector<bool>before;for(const auto&n:names)before.push_back(TClassTable::GetDictNorm(n.c_str())!=nullptr);
 for(int i=2;i<5;++i)if(gSystem->Load(argv[i])<0)throw std::runtime_error("Explicit optional library load failed");
 std::ofstream out(argv[1]);if(!out)throw std::runtime_error("Output unavailable");out<<"{\"classes\":[";
 for(size_t i=0;i<names.size();++i){auto dictionary=TClassTable::GetDictNorm(names[i].c_str());auto*c=dictionary?dictionary():nullptr;if(i)out<<',';out<<"{\"name\":"<<quote(names[i])<<",\"before_explicit_load\":"<<(before[i]?"true":"false")<<",\"dictionary\":"<<((c&&c->HasDictionary())?"true":"false")<<'}';if(!c||!c->HasDictionary())throw std::runtime_error("Requested optional dictionary missing");}
 out<<"],\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"scope\":\"Dictionary availability only; no LoadConfig, value or derivative qualification\"}\n";out.flush();if(!out)throw std::runtime_error("Incomplete output");std::cout<<"Explicit optional dictionaries verified: "<<names.size()<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
