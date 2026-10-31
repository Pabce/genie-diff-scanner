// Read-only ROOT dictionary availability: matches AlgFactory's first lookup.
// No Configure/LoadConfig, physics call, or event generation is performed.
#include <fstream>
#include <iostream>
#include <TROOT.h>
#include <TClass.h>
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char **argv) try {
  if(argc!=3)throw std::runtime_error("usage: native_build_inventory NAMES OUT");
  if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
  std::ifstream in(argv[1]);std::ofstream out(argv[2]);
  if(!in||!out)throw std::runtime_error("Cannot open input/output");
  out<<"{\"schema_version\":1,\"scope\":\"ROOT dictionary lookup only; no LoadConfig\",\"classes\":[";
  std::string name;bool first=true;unsigned count=0;
  while(std::getline(in,name)) {
    if(name.empty())continue;TClass *klass=gROOT->GetClass(name.c_str());
    if(!first)out<<',';first=false;
    out<<"{\"algorithm\":"<<quote(name)<<",\"dictionary_available\":"<<(klass?"true":"false")
       <<",\"status\":"<<quote(klass?"dictionary_present_configuration_unreviewed":"missing_reference_dictionary")<<'}';
    if(++count%20==0)std::cout<<"Checked "<<count<<" native dictionaries\n"<<std::flush;
  }
  out<<"],\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t n=0;n<_dyld_image_count();++n){if(n)out<<',';out<<quote(_dyld_get_image_name(n));}
#endif
  out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write failed");
  std::cout<<"BUILD INVENTORY COMPLETE: "<<count<<" classes\n";
  return 0;
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 2;}
