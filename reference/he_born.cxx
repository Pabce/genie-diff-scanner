// Direct development observer of native Born helper calls; no amplitude copy.
#include <cmath>
#include <fstream>
#include <iostream>
#include "catalogue_json.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Physics/HELepton/XSection/Born.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc!=4||std::string(argv[1])!="Born")throw std::runtime_error("usage: he_born Born INPUT OUTPUT");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("GHE19_00b_00_000");run->SetEventGeneratorList("HEDIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 genie::Born born;std::ifstream input(argv[2]);std::ofstream out(argv[3]);if(!input||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::Born\",\"constants\":["<<genie::constants::kGF<<','<<genie::constants::kMw<<','<<genie::constants::kMz<<','<<genie::PDGLibrary::Instance()->Find(-24)->Width()<<','<<genie::PDGLibrary::Instance()->Find(23)->Width()<<"],\"alpha_real\":"<<born.GetReAlpha()<<",\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(genie::utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";double energy,cosine,mi,mo,eout;size_t count=0;
 while(input>>energy>>cosine>>mi>>mo>>eout){
  if(!std::isfinite(energy)||energy<=0||!std::isfinite(cosine)||std::abs(cosine)>1||mi<=0||mo<0)throw std::runtime_error("Invalid helper input");
  double s=born.GetS(mi,energy),t=born.GetT(mi,mo,s,cosine),u=born.GetU(mi,mo,s,t);
  double a[]={born.PXSecCCR(s,t,mi,mo),born.PXSecCCV(s,t,mi,mo),born.PXSecCCRNC(s,t,mi,mo),born.PXSecCCVNC(s,t,mi,mo),born.PXSecNCVnu(s,t,mi,mo),born.PXSecNCVnubar(s,t,mi,mo)};
  out<<"{\"invariants\":["<<s<<','<<t<<','<<u<<"],\"matrix_elements\":[";for(int i=0;i<6;++i){if(!std::isfinite(a[i]))throw std::runtime_error("Nonfinite amplitude");if(i)out<<',';out<<a[i];}out<<"],\"in_phase_space\":"<<(born.IsInPhaseSpace(mi,mo,energy,eout)?"true":"false")<<"}\n";
  if(++count%100==0){out.flush();std::cout<<"Native Born progress "<<count<<'\n'<<std::flush;}
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete input/output");out.flush();std::cout<<"Native Born complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
