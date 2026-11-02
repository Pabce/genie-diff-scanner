// Read-only grouped AR observer. Exact contiguous outer groups only; the original
// fresh-state observer remains unchanged. Access visibility alone is changed
// in this translation unit; all executed native methods remain unchanged.
#include <cmath>
#include <fstream>
#include <memory>
#include <map>
#include <tuple>
#include <optional>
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
#include <algorithm>
#include <gsl/gsl_integration.h>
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
 if(argc!=4||std::string(argv[1])!="AlvarezRusoProjectionGrouped"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_ar_projection_grouped AlvarezRusoProjectionGrouped INPUT NEW_OUTPUT");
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
 // Retain distinct states across outer rows, reuse one state within each integral.
 std::vector<std::unique_ptr<Interaction>> states;
 // Constants/PDG/configuration are fixed for this process and exported above.
 // No overrides or reconfiguration are accepted by this observer. The key also
 // includes both numerical angular orders, though waves do not depend on them.
 using Group=std::tuple<int,int,int,int,int,int,double,double>;
 std::optional<Group> previous;Interaction*active=nullptr;
 int a,z,cc,probe,n,nphi;double energy,el,ctl;size_t count=0;
 while(in>>a>>z>>cc>>probe>>energy>>el>>ctl>>n>>nphi){
  if(a<2||z<0||z>a||(cc!=0&&cc!=1)||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||n<4||n>128||(nphi!=3&&nphi!=6)||ctl<=-1||ctl>=1)throw std::runtime_error("Invalid projection profile");
  int target=1000000000+z*10000+a*10;unsigned pionpdg=cc?(probe>0?211:-211):111;
  Group key=std::make_tuple(a,z,cc,probe,n,nphi,energy,el);
  if(!previous||*previous!=key){
   states.emplace_back(cc?Interaction::COHCC(target,probe,pionpdg,energy):Interaction::COHNC(target,probe,pionpdg,energy));active=states.back().get();previous=key;
  }
  auto*state=active;
  const double ml=state->FSPrimLepton()->Mass(),direct_ml=cc?(std::abs(probe)==12?c.ElectronMass():(std::abs(probe)==14?c.MuonMass():c.TauMass())):0.,mpi=cc?c.PiPMass():c.Pi0Mass(),hb=c.HBar();
  const double e=energy/hb,ell=el/hb,epi=e-ell,nu=energy-el;
  const double pl=std::sqrt(std::max(0.,el*el-ml*ml)),stl=std::sqrt(1-ctl*ctl);
  TLorentzVector lepton(pl*stl,0.,pl*ctl,el),beam(0.,0.,energy,energy);double q2=-(beam-lepton).Mag2(),x=q2/(2*nu*constants::kNucleonMass),y=nu/energy;
  state->KinePtr()->Setx(x);state->KinePtr()->Sety(y);utils::kinematics::UpdateWQ2FromXY(state);state->KinePtr()->SetFSLeptonP4(lepton);
  bool supported=alg->ValidProcess(state)&&alg->ValidKinematics(state);double integral=0.,lower=-1.;size_t evaluations=0;std::vector<double>edges;
  if(supported&&ell>direct_ml&&epi>mpi){
   const double kl=std::sqrt(ell*ell-direct_ml*direct_ml),pp=std::sqrt(epi*epi-mpi*mpi);
   TVector3 q(-kl*stl,0.,e-kl*ctl);double qm=q.Mag();TVector3 axis=(1/qm)*q,first(axis.Z(),0.,-axis.X()),second(0.,1.,0.);
   lower=std::max(-1.,(qm*qm+pp*pp-std::pow(2/hb,2))/(2*qm*pp));edges={lower,1.};
   const double mn=c.NucleonMass();for(double sign:{1.,-1.}){double root=(4*(std::pow(mn+sign*epi,2)-std::pow(mn+mpi,2))-qm*qm-pp*pp)/(2*qm*pp);if(root>lower&&root<1.)edges.push_back(root);}
   std::sort(edges.begin(),edges.end());
   std::unique_ptr<gsl_integration_glfixed_table,decltype(&gsl_integration_glfixed_table_free)>rule(gsl_integration_glfixed_table_alloc(n),gsl_integration_glfixed_table_free);
   if(!rule)throw std::runtime_error("Quadrature allocation failed");
   if(lower<1.)for(size_t panel=1;panel<edges.size();++panel){
    if(edges[panel]<=edges[panel-1])continue;
    for(int i=0;i<n;++i){double u,weight;gsl_integration_glfixed_point(edges[panel-1],edges[panel],i,&u,&weight,rule.get());double angular=0.;
     for(int k=0;k<nphi;++k){double phi=constants::kPi/6+2*constants::kPi*k/nphi;TVector3 direction=u*axis+std::sqrt(1-u*u)*(std::cos(phi)*first+std::sin(phi)*second);
      state->KinePtr()->SetHadSystP4(TLorentzVector(pp*hb*direction,nu));double value=alg->XSec(state,kPSElOlOpifE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native projection point");angular+=value;
      if(++evaluations%128==0)std::cout<<"AR projection row "<<count<<" evaluated "<<evaluations<<" nodes\n"<<std::flush;
     }
     integral+=weight*angular*(2*constants::kPi/nphi);
    }
   }
   integral*=2*constants::kPi;
  }
  out<<"{\"value\":";number(out,integral);out<<",\"n\":"<<n<<",\"azimuth_nodes\":"<<nphi<<",\"evaluations\":"<<evaluations<<",\"supported\":"<<(supported?"true":"false")<<",\"lower\":"<<lower<<",\"edges\":[";
  for(size_t i=0;i<edges.size();++i){if(i)out<<',';out<<edges[i];}out<<"],\"lepton_mass\":"<<ml<<",\"direct_lepton_mass\":"<<direct_ml<<",\"direct_pion_mass\":"<<mpi<<",\"target_mass\":"<<PDGLibrary::Instance()->Find(target)->Mass()<<",\"x\":"<<x<<",\"y\":"<<y<<",\"q2\":"<<q2<<"}\n";
  out.flush();std::cout<<"AR projection progress "<<++count<<" rows\n"<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
