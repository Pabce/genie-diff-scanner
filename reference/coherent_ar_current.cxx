// Read-only direct AR point/current observer. Access visibility alone is changed
// in this translation unit; all executed native methods remain unchanged.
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
#include <TMath.h>
#include <Math/SMatrix.h>
#include <Math/SVector.h>
#include <Math/LorentzVector.h>
#include "Physics/Coherent/XSection/ARSampledNucleus.h"
#include "Physics/Coherent/XSection/ARConstants.h"
#include "Physics/Coherent/XSection/ARWavefunction.h"
#include "Physics/NuclearState/NuclearUtils.h"
#define private public
#include "Physics/Coherent/XSection/AlvarezRusoCOHPiPDXSec.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
using namespace genie::alvarezruso;
void number(std::ostream&o,double x){if(std::isfinite(x))o<<x;else o<<"null";}
int main(int argc,char**argv)try{
 if(argc!=4||std::string(argv[1])!="AlvarezRusoCurrent"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_ar_current AlvarezRusoCurrent INPUT NEW_OUTPUT");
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
 out<<"],\"current_constants\":{\"axial_mass_nucleon_GeV\":"<<c.Ma_Nucleon()<<",\"vector_mass_nucleon_GeV\":"<<c.Mv_Nucleon()<<",\"axial_mass_delta_GeV\":"<<c.Ma_Delta()<<",\"vector_mass_delta_GeV\":"<<c.Mv_Delta()<<",\"axial_coupling\":"<<c.GAxial()<<",\"ca5_a\":"<<c.CA5_A()<<",\"ca5_b\":"<<c.CA5_B()<<",\"pion_decay_constant\":"<<c.PiDecayConst()<<",\"sin_weinberg\":"<<c.SinWeinbergAngle()<<"},\"electroweak\":{\"gf_fermi_units\":"<<c.GFermi()<<",\"cos_cabibbo\":"<<c.CosCabibboAngle()<<",\"cm38_conversion\":"<<c.cm38Conversion()<<"}}\n";
 std::map<std::tuple<int,int,int,int>,std::unique_ptr<AlvarezRusoCOHPiPDXSec>> parents;
 int a,z,cc,sign,mode;double energy,el,tl,tp,phi;size_t count=0;
 while(in>>a>>z>>cc>>sign>>energy>>el>>tl>>tp>>phi>>mode){
  if(a<2||z<0||z>a||(cc!=0&&cc!=1)||(sign!=1&&sign!=-1))throw std::runtime_error("Invalid target/current/sign");
  if(mode==0){out<<"{\"j0\":"<<TMath::BesselJ0(energy)<<",\"j1\":"<<TMath::BesselJ1(energy)<<"}\n";continue;}
  if(mode!=1)throw std::runtime_error("Mode0 Bessel,1 directfivefold");
  auto key=std::make_tuple(a,z,cc,sign);auto&parent=parents[key];
  if(!parent)parent.reset(new AlvarezRusoCOHPiPDXSec(z,a,cc?kCC:kNC,kMu,sign>0?kNu:kAntiNu));
  auto value=parent->DXSec(energy,el,tl,0.,tp,phi);
  out<<"{\"value\":";number(out,value);out<<",\"lepton_mass\":"<<parent->GetLeptonMass()<<",\"pion_mass\":"<<parent->GetPiMass()<<",\"current\":[";
  for(unsigned i=0;i<4;++i){if(i)out<<',';out<<'[';if(std::isfinite(value)&&value!=0){number(out,parent->fJ_hadronic[i].real());out<<',';number(out,parent->fJ_hadronic[i].imag());}else out<<"null,null";out<<']';}
  out<<"]}\n";out.flush();std::cout<<"AR current progress "<<++count<<" rows\n"<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"AR dependency complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
