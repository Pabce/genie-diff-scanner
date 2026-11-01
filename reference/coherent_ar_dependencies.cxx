// Read-only public-method observer for Alvarez-Ruso density/eikonal dependencies.
#include <cmath>
#include <fstream>
#include <memory>
#include <map>
#include <tuple>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/Algorithm.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/Coherent/XSection/AlvarezRusoCOHPiPDXSec.h"
#include "Physics/Coherent/XSection/AREikonalSolution.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
using namespace genie::alvarezruso;
void number(std::ostream&o,double x){if(std::isfinite(x))o<<x;else o<<"null";}
int main(int argc,char**argv)try{
 if(argc!=4||std::string(argv[1])!="AlvarezRusoDependencies"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_ar_dependencies AlvarezRusoDependencies INPUT NEW_OUTPUT");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*alg=AlgFactory::Instance()->GetAlgorithm("genie::AlvarezRusoCOHPiPXSec","Default");
 if(!alg)throw std::runtime_error("Missing AR algorithm");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);
 ARConstants c;
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"constants\":{\"hbar\":"<<c.HBar()<<",\"nucleon_mass\":"<<c.NucleonMass()<<",\"charged_pion_mass\":"<<c.PiPMass()<<",\"delta_mass\":"<<c.DeltaPMass()<<",\"rho0\":"<<c.Rho0()<<",\"fstar\":"<<c.DeltaNCoupling()<<"},\"neutral_pion_mass\":"<<c.Pi0Mass()<<",\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","AlvarezRusoCOHPiPXSec.xml","COHXSecAR.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 std::map<std::tuple<int,int,int>,std::unique_ptr<AlvarezRusoCOHPiPDXSec>> parents;
 int a,z,cc,mode;double radius,cosine,epi;size_t count=0;
 while(in>>a>>z>>cc>>mode>>radius>>cosine>>epi){
  if(a<2||z<0||z>a||(cc!=0&&cc!=1)||!std::isfinite(radius)||!std::isfinite(cosine)||!std::isfinite(epi))throw std::runtime_error("Invalid input");
  auto key=std::make_tuple(a,z,cc);auto&parent=parents[key];
  if(!parent)parent.reset(new AlvarezRusoCOHPiPDXSec(z,a,cc?kCC:kNC,kMu,kNu));
  auto&n=parent->GetNucleus();out<<"{\"matter\":";number(out,n.CalcMatterDensity(radius));out<<",\"centres\":";number(out,n.CalcNumberDensity(radius));
  out<<",\"radius_max\":"<<n.RadiusMax()<<",\"pion_mass\":"<<parent->GetPiMass()<<",\"sampling\":"<<n.GetSampling();
  if(mode==1){AREikonalSolution wave(false,parent.get());auto value=wave.Element(radius,cosine,epi);out<<",\"real\":";number(out,value.real());out<<",\"imag\":";number(out,value.imag());}
  else if(mode==2){out<<",\"sample_points_1\":[";for(unsigned i=0;i<n.GetNDensities();++i){if(i)out<<',';out<<n.SamplePoint1(i);}out<<"],\"sample_points_2\":[";for(unsigned i=0;i<n.GetNDensities();++i){if(i)out<<',';out<<n.SamplePoint2(i);}out<<']';}
  else if(mode!=0)throw std::runtime_error("Mode must be 0 density,1 wave or2 sampling");
  out<<"}\n";
  if(++count%25==0){out.flush();std::cout<<"AR dependency progress "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"AR dependency complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
