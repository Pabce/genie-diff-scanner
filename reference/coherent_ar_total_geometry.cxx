// Ordinary AR wrapper kinematics only. No XSec, current, waves or Integral call.
#include <cmath>
#include <fstream>
#include <memory>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Physics/Coherent/XSection/ARConstants.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc!=4||std::string(argv[1])!="AlvarezRusoGeometry"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_ar_total_geometry AlvarezRusoGeometry INPUT NEW_OUTPUT");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*alg=dynamic_cast<const XSecAlgorithmI*>(AlgFactory::Instance()->GetAlgorithm("genie::AlvarezRusoCOHPiPXSec","Default"));if(!alg)throw std::runtime_error("Missing AR algorithm");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);alvarezruso::ARConstants c;
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"hbar\":"<<c.HBar()<<",\"wrapper_constants\":{\"nucleon_mass\":"<<constants::kNucleonMass<<",\"pion_mass\":"<<constants::kPionMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"epsilon\":"<<controls::kASmallNum<<",\"cm2\":"<<units::cm2<<"},\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","AlvarezRusoCOHPiPXSec.xml","COHXSecAR.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int a,z,cc,probe;double e,el,co;size_t rows=0;
 while(in>>a>>z>>cc>>probe>>e>>el>>co){
  if(a<2||a>999||z<0||z>a||(cc!=0&&cc!=1)||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||!std::isfinite(e)||e<=0||!std::isfinite(el)||el<0||!std::isfinite(co)||co< -1||co>1)throw std::runtime_error("Invalid explicit geometry input");
  const int target=1000000000+z*10000+a*10;auto*pdg=PDGLibrary::Instance()->Find(target);if(!pdg)throw std::runtime_error("Target absent from native PDG database");
  unsigned pion=cc?(probe>0?211:-211):111;std::unique_ptr<Interaction> state(cc?Interaction::COHCC(target,probe,pion,e):Interaction::COHNC(target,probe,pion,e));
  double ml=state->FSPrimLepton()->Mass(),p2=el*el-ml*ml;if(!std::isfinite(p2))throw std::runtime_error("Derived momentum overflow");double p=std::sqrt(std::max(0.,p2));
  TLorentzVector beam(0,0,e,e),lepton(p*std::sqrt(1-co*co),0,p*co,el);double nu=e-el,q2=-(beam-lepton).Mag2();if(!std::isfinite(q2)||nu<=0)throw std::runtime_error("Unsupported nonpositive transfer or invariant overflow");
  double x=q2/(2*nu*constants::kNucleonMass),y=nu/e;state->KinePtr()->Setx(x);state->KinePtr()->Sety(y);state->KinePtr()->SetFSLeptonP4(lepton);
  const auto&phase=state->PhaseSpace();auto xl=phase.XLim(),yl=phase.YLim();double threshold=phase.Threshold();
  const double dml=cc?(std::abs(probe)==12?c.ElectronMass():(std::abs(probe)==14?c.MuonMass():c.TauMass())):0.,mpi=cc?c.PiPMass():c.Pi0Mass();
  for(double v:{x,y,q2,xl.min,xl.max,yl.min,yl.max,threshold,dml,mpi})if(!std::isfinite(v))throw std::runtime_error("Nonfinite native geometry");
  out<<"{\"target_mass\":"<<pdg->Mass()<<",\"lepton_mass\":"<<ml<<",\"direct_lepton_mass\":"<<dml<<",\"direct_pion_mass\":"<<mpi<<",\"threshold\":"<<threshold<<",\"xmin\":"<<xl.min<<",\"xmax\":"<<xl.max<<",\"ymin\":"<<yl.min<<",\"ymax\":"<<yl.max<<",\"x\":"<<x<<",\"y\":"<<y<<",\"q2\":"<<q2<<",\"valid_process\":"<<(alg->ValidProcess(state.get())?"true":"false")<<",\"valid_kinematics\":"<<(alg->ValidKinematics(state.get())?"true":"false")<<"}\n";out.flush();if(++rows%32==0)std::cout<<"AR geometry checkpoint "<<rows<<" rows\n"<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"AR geometry complete "<<rows<<" rows; no current or XSec calls\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
