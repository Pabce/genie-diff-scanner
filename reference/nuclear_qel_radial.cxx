// Resolve the native ordinary nuclear-QE vertex/model contract without draws.
// This is a development metadata/measure oracle, not a native total estimator.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include "Physics/NuclearState/NuclearModelI.h"
// Existing nonvirtual selector only; no source, class layout or ABI change.
#define private public
#include "Physics/NuclearState/NuclearModelMap.h"
#undef private
#include "Physics/NuclearState/NuclearUtils.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Interaction/Target.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Units.h"
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

int main(int argc,char **argv)try {
 using namespace genie;
 if(argc!=2)throw std::runtime_error("nuclear_qel_radial OUTPUT");
 if(std::ifstream(argv[1]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 unsetenv("GXMLPATH");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");
 run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *factory=AlgFactory::Instance();
 const auto *model=factory->GetAlgorithm("genie::LwlynSmithQELCCPXSec","Dipole");
 const auto *integrator=model->SubAlg("XSec-Integrator");
 const auto &ic=integrator->GetConfig();
 const auto vertex_id=ic.Exists("VertexGenAlg")?ic.GetAlg("VertexGenAlg"):RgAlg("genie::VertexGenerator","Default");
 const auto *vertex=factory->GetAlgorithm(vertex_id.name,vertex_id.config);
 const auto *nuclear=dynamic_cast<const NuclearModelI*>(model->SubAlg("IntegralNuclearModel"));
 if(!nuclear)throw std::runtime_error("Missing nuclear model");
 Target target(6,12,2112);const auto *selected=nuclear;
 std::string selected_key="IntegralNuclearModel";
 if(const auto *map=dynamic_cast<const NuclearModelMap*>(nuclear)) {
  selected=map->SelectModel(target);selected_key="NuclearModel";
  const std::string prefix="NuclearModel@Pdg=";
  for(const auto &entry:map->GetConfig().GetItemMap())if(entry.first.find(prefix)==0) {
   const long long pdg=std::stoll(entry.first.substr(prefix.size()));
   if((pdg/10000)%1000==target.Z()){selected_key=entry.first;break;}
  }
 }
 if(!selected)throw std::runtime_error("Missing selected nuclear child");
 const auto &vc=vertex->GetConfig();const double r0=vc.GetDouble("NUCL-R0");
 const int method=vc.GetInt("VtxGenerationMethod");
 const double radius=r0*std::pow(target.A(),1./3.),rmax=(method==0?1.:3.)*radius;
 auto radial_density=[&](double r){return r*r*(method==0?1.:utils::nuclear::Density(r,target.A()));};
 double envelope=0.;int envelope_points=0;
 for(double r=0;r<3*radius;r+=radius/40.){envelope=std::max(envelope,radial_density(r));++envelope_points;}
 envelope*=1.2;
 double lo=0.,hi=rmax;
 for(int i=0;i<120;++i){const double a=lo+(hi-lo)/3,b=hi-(hi-lo)/3;if(radial_density(a)<radial_density(b))lo=a;else hi=b;}
 const double peak=(lo+hi)/2;
 std::ofstream out(argv[1]);out<<std::setprecision(17);
 auto algorithm=[&](const Algorithm *a){out<<"{\"name\":"<<quote(a->Id().Name())<<",\"config\":"<<quote(a->Id().Config())<<",\"registry\":";registry(out,a->GetConfig());out<<'}';};
 out<<"{\"fixture\":\"direct LS/Dipole after G21 bootstrap; not tune dispatch closure\",\"model\":";algorithm(model);
 out<<",\"integrator\":";algorithm(integrator);out<<",\"vertex\":";algorithm(vertex);
 out<<",\"nuclear\":";algorithm(nuclear);out<<",\"selected_nuclear_child\":";algorithm(selected);
 out<<",\"selected_key\":"<<quote(selected_key)<<",\"target\":[12,6,2112],\"hbarc\":"<<1/units::fermi;
 // These optional reads reproduce NewQELXSec::LoadConfig defaults explicitly.
 out<<",\"effective_integrator_controls\":{\"AverageOverNucleons\":"<<((ic.Exists("AverageOverNucleons")?ic.GetBool("AverageOverNucleons"):true)?"true":"false")
    <<",\"AverageOverNucleons_from_registry\":"<<(ic.Exists("AverageOverNucleons")?"true":"false")
    <<",\"NumNucleonThrows\":"<<(ic.Exists("NumNucleonThrows")?ic.GetInt("NumNucleonThrows"):5000)
    <<",\"SF-MinAngleEMscattering\":"<<(ic.Exists("SF-MinAngleEMscattering")?ic.GetDouble("SF-MinAngleEMscattering"):0.)<<'}';
 out<<",\"r0\":"<<r0<<",\"method\":"<<method<<",\"rmax\":"<<rmax
    <<",\"vertex_envelope\":{\"grid_points\":"<<envelope_points<<",\"height\":"<<envelope<<",\"peak_radius\":"<<peak<<",\"peak_height\":"<<radial_density(peak)<<",\"peak_to_envelope\":"<<radial_density(peak)/envelope<<'}';
 out<<",\"radial_density_samples\":[";
 for(int i=0;i<=64;++i){if(i)out<<',';const double r=rmax*i/64.;out<<'['<<r<<','<<radial_density(r)<<','<<selected->LocalFermiMomentum(target,2112,r)<<']';}
 out<<"],\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write failed");
 std::cout<<"Resolved native nuclear-QE integrator, vertex and C12 child; no random draws\n";
 std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
