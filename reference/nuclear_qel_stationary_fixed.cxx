// Stationary native observer: fixed Gaussian projection with unsquared affine cuts.
#include <cmath>
#include <limits>
#include <map>
#include <fstream>
#include <iostream>
#include <memory>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/NuclearState/PauliBlocker.h"
#include "Physics/QuasiElastic/XSection/QELUtils.h"
#include "Physics/QuasiElastic/XSection/LwlynSmithQELCCPXSec.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
#include <array>
#include "nuclear_qel_stationary_fixed_native.h"
void p4(std::ostream&out,const TLorentzVector&v){out<<'['<<v.Px()<<','<<v.Py()<<','<<v.Pz()<<','<<v.E()<<']';}
int main(int argc,char **argv)try{
 if(argc<7)throw std::runtime_error("nuclear_qel_stationary_fixed INPUT OUTPUT DO_PAULI RELTOL Q_ORDER PHI_ORDER [XML_KEY=DOUBLE ...]");if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");unsetenv("GXMLPATH");
 fixed_angular_q_order=std::stoi(argv[5]);fixed_angular_phi_order=std::stoi(argv[6]);if(fixed_angular_q_order<2||fixed_angular_phi_order<2)throw std::runtime_error("Invalid angular order");
 gsl_set_error_handler_off();const double reltol=std::stod(argv[4]);if(!(reltol>0&&reltol<.1))throw std::runtime_error("Invalid relative tolerance");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=7;i<argc;++i){std::string s=argv[i];auto eq=s.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");tunable->Set(s.substr(0,eq),std::stod(s.substr(eq+1)));}tunable->RestoreItemLocks();tunable->Lock();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::LwlynSmithQELCCPXSec","Dipole");Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("DoPauliBlocking",bool(std::stoi(argv[3])));cfg.RestoreItemLocks();cfg.Lock();LwlynSmithQELCCPXSec model;model.Configure(cfg);
 auto *nuclear=dynamic_cast<const NuclearModelI*>(model.SubAlg("IntegralNuclearModel"));auto *blocker=dynamic_cast<const PauliBlocker*>(model.SubAlg("PauliBlockerAlg"));if(!nuclear||!blocker)throw std::runtime_error("Missing nuclear services");
 std::ofstream out(argv[2]);std::ifstream in(argv[1]);out<<std::setprecision(17)<<"{\"angular_projection\":\"stationary-unsquared-cubic-linear-Q2-and-linear-phi\",\"angular_q_order\":"<<fixed_angular_q_order<<",\"angular_phi_order\":"<<fixed_angular_phi_order<<",\"angular_error_available\":false,\"registry\":";registry(out,model.GetConfig());auto *ff=model.SubAlg("FormFactorsAlg");out<<",\"ff_registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());out<<",\"nuclear_registry\":";registry(out,nuclear->GetConfig());out<<",\"pauli_registry\":";registry(out,blocker->GetConfig());out<<",\"masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"gf\":"<<constants::kGF<<",\"pion_mass\":"<<constants::kPionMass<<",\"average_nucleon_mass\":"<<constants::kNucleonMass<<",\"local_hbarc\":"<<1/units::fermi<<",\"pauli_hbarc\":"<<constants::kLightSpeed*constants::kPlankConstant/units::fermi<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int probe,a,z;double energy,px,py,pz,removal,radius,cosine,phi;std::string mode;size_t count=0;
 while(in>>probe>>a>>z>>energy>>px>>py>>pz>>removal>>radius>>cosine>>phi>>mode){
  if(px!=0.||py!=0.||pz!=0.)throw std::runtime_error("Stationary observer requires exactly zero spatial momentum");
  if(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16)throw std::runtime_error("Unsupported probe");const int hit=probe>0?2112:2212;const int ion=1000000000+10000*z+10*a;
  std::unique_ptr<Interaction> interaction(Interaction::QELCC(ion,hit,probe,energy));auto *target=interaction->InitState().TgtPtr();target->SetHitNucPosition(radius);interaction->KinePtr()->SetQ2(0.);nuclear->SetMomentum3(TVector3(px,py,pz));nuclear->SetRemovalEnergy(removal);
  auto mass=[](int a,int z){auto *p=PDGLibrary::Instance()->Find(1000000000+10000*z+10*a);return p?p->Mass():0.;};const double nucleus=target->Mass(),remnant=mass(a-1,z-(hit==2212)),isobar=mass(a,z+(probe>0?1:-1));
  if((mode=="UseGroundStateRemnant"&&remnant<=0)||(mode=="ValenciaStyleQValue"&&isobar<=0))throw std::runtime_error("Required native nuclear mass missing");
  const auto binding_mode=utils::StringToQELBindingMode(mode);double binding=0.;utils::BindHitNucleon(*interaction,*nuclear,binding,binding_mode);const double bound_energy=target->HitNucP4().E();
  std::cout<<"Native angular state "<<(count+1)<<" probe "<<probe<<" E "<<energy<<std::endl;
  AngularNative projection(interaction.get(),nuclear,&model,binding_mode,binding,bool(std::stoi(argv[3])),blocker->GetFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius),reltol);const auto integral=projection.integrate();const double value=integral.value;std::cout<<"Native angular completed state "<<(count+1)<<" calls "<<integral.calls<<" failures "<<integral.failures<<std::endl;const auto limits=interaction->PhaseSpace().Q2Lim();const auto &lepton=interaction->Kine().FSLeptonP4();const auto &recoil=interaction->Kine().HadSystP4();
  const double mi=PDGLibrary::Instance()->Find(hit)->Mass();TLorentzVector on_hit(target->HitNucP4().Vect(),std::sqrt(mi*mi+target->HitNucP4().Vect().Mag2()));const auto qt=recoil-on_hit;
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite native rate");
  out<<"{\"probe\":"<<probe<<",\"a\":"<<a<<",\"z\":"<<z<<",\"energy\":"<<energy<<",\"momentum\":["<<px<<','<<py<<','<<pz<<"],\"removal_input\":"<<removal<<",\"radius\":"<<radius<<",\"cosine\":"<<cosine<<",\"phi\":"<<phi<<",\"binding_mode\":"<<quote(mode)<<",\"nucleus_mass\":"<<nucleus<<",\"remnant_mass\":"<<remnant<<",\"isobar_mass\":"<<isobar<<",\"kf_initial\":"<<nuclear->LocalFermiMomentum(*target,hit,radius)<<",\"kf_final\":"<<nuclear->LocalFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius)<<",\"pauli_kf\":"<<blocker->GetFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius)<<",\"bound_energy\":"<<bound_energy<<",\"bound_removal\":"<<binding<<",\"relative_tolerance\":"<<reltol<<",\"estimated_outer_error\":"<<"null"<<",\"max_inner_error\":"<<"null"<<",\"integration_failures\":"<<integral.failures<<",\"native_calls\":"<<integral.calls<<",\"panels\":"<<integral.panels<<",\"value\":"<<value<<",\"q2\":"<<interaction->Kine().Q2()<<",\"q2_tilde\":"<<-qt.Mag2()<<",\"q0_tilde\":"<<qt.E()<<",\"q2_limits\":["<<limits.min<<','<<limits.max<<"],\"lepton\":";p4(out,lepton);out<<",\"recoil\":";p4(out,recoil);out<<",\"delta_factor\":"<<(lepton.E()>0?utils::EnergyDeltaFunctionSolutionQEL(*interaction):0.)<<"}\n";
  out.flush();
  if(++count%100==0){out.flush();std::cout<<"Nuclear COM progress "<<count<<" states\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");out.flush();std::cout<<"Nuclear COM completed "<<count<<" states\n";std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
