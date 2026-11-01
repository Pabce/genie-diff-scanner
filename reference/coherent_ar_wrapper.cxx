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
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/KineUtils.h"
#include <vector>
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
 if(argc!=4||std::string(argv[1])!="AlvarezRusoWrapper"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_ar_wrapper AlvarezRusoWrapper INPUT NEW_OUTPUT");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*alg=dynamic_cast<const XSecAlgorithmI*>(AlgFactory::Instance()->GetAlgorithm("genie::AlvarezRusoCOHPiPXSec","Default"));
 if(!alg)throw std::runtime_error("Missing AR algorithm");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);
 ARConstants c;
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"constants\":{\"hbar\":"<<c.HBar()<<",\"nucleon_mass\":"<<c.NucleonMass()<<",\"charged_pion_mass\":"<<c.PiPMass()<<",\"delta_mass\":"<<c.DeltaPMass()<<",\"rho0\":"<<c.Rho0()<<",\"fstar\":"<<c.DeltaNCoupling()<<"},\"neutral_pion_mass\":"<<c.Pi0Mass()<<",\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","AlvarezRusoCOHPiPXSec.xml","COHXSecAR.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"current_constants\":{\"axial_mass_nucleon_GeV\":"<<c.Ma_Nucleon()<<",\"vector_mass_nucleon_GeV\":"<<c.Mv_Nucleon()<<",\"axial_mass_delta_GeV\":"<<c.Ma_Delta()<<",\"vector_mass_delta_GeV\":"<<c.Mv_Delta()<<",\"axial_coupling\":"<<c.GAxial()<<",\"ca5_a\":"<<c.CA5_A()<<",\"ca5_b\":"<<c.CA5_B()<<",\"pion_decay_constant\":"<<c.PiDecayConst()<<",\"sin_weinberg\":"<<c.SinWeinbergAngle()<<"},\"electroweak\":{\"gf_fermi_units\":"<<c.GFermi()<<",\"cos_cabibbo\":"<<c.CosCabibboAngle()<<",\"cm38_conversion\":"<<c.cm38Conversion()<<"},\"wrapper_constants\":{\"nucleon_mass\":"<<constants::kNucleonMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"epsilon\":"<<controls::kASmallNum<<",\"cm2\":"<<units::cm2<<"}}\n";
 // Keep every Interaction alive: native wrapper caches its child by pointer.
 std::vector<std::unique_ptr<Interaction>> states;
 int a,z,cc,probe;double energy,el,tl,tp,phi;size_t count=0;
 while(in>>a>>z>>cc>>probe>>energy>>el>>tl>>tp>>phi){
  if(a<2||z<0||z>a||(cc!=0&&cc!=1)||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16))throw std::runtime_error("Invalid target/current/probe");
  int target=1000000000+z*10000+a*10;unsigned pion=cc?(probe>0?211:-211):111;
  states.emplace_back(cc?Interaction::COHCC(target,probe,pion,energy):Interaction::COHNC(target,probe,pion,energy));
  auto*state=states.back().get();double ml=state->FSPrimLepton()->Mass(),mpi=cc?constants::kPionMass:constants::kPi0Mass;
  double nu=energy-el,pl=std::sqrt(std::max(0.,el*el-ml*ml)),pp=std::sqrt(std::max(0.,nu*nu-mpi*mpi));
  TLorentzVector lepton(pl*std::sin(tl),0.,pl*std::cos(tl),el);
  TLorentzVector hadron(pp*std::sin(tp)*std::cos(phi),pp*std::sin(tp)*std::sin(phi),pp*std::cos(tp),nu);
  TLorentzVector beam(0.,0.,energy,energy);double q2=-(beam-lepton).Mag2(),x=q2/(2*nu*constants::kNucleonMass),y=nu/energy;
  state->KinePtr()->Setx(x);state->KinePtr()->Sety(y);utils::kinematics::UpdateWQ2FromXY(state);
  state->KinePtr()->SetFSLeptonP4(lepton);state->KinePtr()->SetHadSystP4(hadron);
  double value=alg->XSec(state,kPSElOlOpifE),reduced=alg->XSec(state,kPSElOlTpifE);
  double direct_ml=cc?(std::abs(probe)==12?c.ElectronMass():(std::abs(probe)==14?c.MuonMass():c.TauMass())):0.;
  auto xl=state->PhaseSpace().XLim(),yl=state->PhaseSpace().YLim();
  out<<"{\"value\":";number(out,value);out<<",\"azimuth_reduced\":";number(out,reduced);
  out<<",\"polar_integrand\":";number(out,reduced*std::sin(tl)*std::sin(tp));
  out<<",\"lepton_mass\":"<<ml<<",\"direct_lepton_mass\":"<<direct_ml<<",\"direct_pion_mass\":"<<(cc?c.PiPMass():c.Pi0Mass());
  out<<",\"target_mass\":"<<PDGLibrary::Instance()->Find(target)->Mass()<<",\"x\":"<<x<<",\"y\":"<<y<<",\"q2\":"<<q2;
  out<<",\"threshold\":"<<state->PhaseSpace().Threshold()<<",\"xlimits\":["<<xl.min<<','<<xl.max<<"],\"ylimits\":["<<yl.min<<','<<yl.max<<']';
  out<<",\"valid_process\":"<<(alg->ValidProcess(state)?"true":"false")<<",\"valid_kinematics\":"<<(alg->ValidKinematics(state)?"true":"false")<<"}\n";
  out.flush();std::cout<<"AR wrapper progress "<<++count<<" rows\n"<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
