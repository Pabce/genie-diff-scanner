// Direct native incoming-beam COM coordinate oracle. Input cosine column is true Q2.
#include <cmath>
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
void p4(std::ostream&out,const TLorentzVector&v){out<<'['<<v.Px()<<','<<v.Py()<<','<<v.Pz()<<','<<v.E()<<']';}
int main(int argc,char **argv)try{
 if(argc<4)throw std::runtime_error("nuclear_qel_angles INPUT OUTPUT DO_PAULI [XML_KEY=DOUBLE ...]");if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");unsetenv("GXMLPATH");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");tunable->Set(s.substr(0,eq),std::stod(s.substr(eq+1)));}tunable->RestoreItemLocks();tunable->Lock();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::LwlynSmithQELCCPXSec","Dipole");Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("DoPauliBlocking",bool(std::stoi(argv[3])));cfg.RestoreItemLocks();cfg.Lock();LwlynSmithQELCCPXSec model;model.Configure(cfg);
 auto *nuclear=dynamic_cast<const NuclearModelI*>(model.SubAlg("IntegralNuclearModel"));auto *blocker=dynamic_cast<const PauliBlocker*>(model.SubAlg("PauliBlockerAlg"));if(!nuclear||!blocker)throw std::runtime_error("Missing nuclear services");
 std::ofstream out(argv[2]);std::ifstream in(argv[1]);out<<std::setprecision(17)<<"{\"registry\":";registry(out,model.GetConfig());auto *ff=model.SubAlg("FormFactorsAlg");out<<",\"ff_registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());out<<",\"nuclear_registry\":";registry(out,nuclear->GetConfig());out<<",\"pauli_registry\":";registry(out,blocker->GetConfig());out<<",\"masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"gf\":"<<constants::kGF<<",\"pion_mass\":"<<constants::kPionMass<<",\"average_nucleon_mass\":"<<constants::kNucleonMass<<",\"pauli_hbarc\":"<<constants::kLightSpeed*constants::kPlankConstant/units::fermi<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int probe,a,z;double energy,px,py,pz,removal,radius,cosine,phi;std::string mode;size_t count=0;
 while(in>>probe>>a>>z>>energy>>px>>py>>pz>>removal>>radius>>cosine>>phi>>mode){
  if(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16)throw std::runtime_error("Unsupported probe");const int hit=probe>0?2112:2212;const int ion=1000000000+10000*z+10*a;
  std::unique_ptr<Interaction> interaction(Interaction::QELCC(ion,hit,probe,energy));auto *target=interaction->InitState().TgtPtr();target->SetHitNucPosition(radius);interaction->KinePtr()->SetQ2(0.);nuclear->SetMomentum3(TVector3(px,py,pz));nuclear->SetRemovalEnergy(removal);
  auto mass=[](int a,int z){auto *p=PDGLibrary::Instance()->Find(1000000000+10000*z+10*a);return p?p->Mass():0.;};const double nucleus=target->Mass(),remnant=mass(a-1,z-(hit==2212)),isobar=mass(a,z+(probe>0?1:-1));
  if((mode=="UseGroundStateRemnant"&&remnant<=0)||(mode=="ValenciaStyleQValue"&&isobar<=0))throw std::runtime_error("Required native nuclear mass missing");
  const auto binding_mode=utils::StringToQELBindingMode(mode);double binding=0.;utils::BindHitNucleon(*interaction,*nuclear,binding,binding_mode);const double bound_energy=target->HitNucP4().E();
  const double requested_q2=cosine,beam_phi=phi;
  TLorentzVector beam(0.,0.,energy,energy),total=beam+target->HitNucP4();TVector3 beta=total.BoostVector();TLorentzVector beam_star=beam;beam_star.Boost(-beta);
  const double ml=interaction->FSPrimLepton()->Mass(),mf=interaction->RecoilNucleon()->Mass(),s=total.Mag2();
  double q2_slope=0.;bool angular_physical=false;
  if(s>(mf+ml)*(mf+ml)){
   double root=std::sqrt(s),el=(s-mf*mf+ml*ml)/(2*root),ps=std::sqrt(std::max(0.,el*el-ml*ml));q2_slope=2*beam_star.E()*ps;
   double c=(2*beam_star.E()*el-ml*ml-requested_q2)/q2_slope;angular_physical=std::abs(c)<=1.;c=std::max(-1.,std::min(1.,c));
   TVector3 ez=beam_star.Vect().Unit(),ey=ez.Cross(beta),ex;
   if(ey.Mag()>0.){ey=ey.Unit();ex=ey.Cross(ez).Unit();}else{ex=TVector3(1.,0.,0.);ey=TVector3(0.,1.,0.);}
   TVector3 direction=c*ez+std::sqrt(std::max(0.,1-c*c))*(std::cos(beam_phi)*ex+std::sin(beam_phi)*ey);
   TVector3 z(0.,0.,1.),rotation=z.Cross(beta).Unit(),nx(1.,0.,0.),ny(0.,1.,0.),nz=z;double angle=beta.Angle(z);
   if(beta.Perp()==0.&&beta.Z()<0.){rotation=TVector3(0.,1.,0.);angle=constants::kPi;}
   if(rotation.Mag()>=controls::kASmallNum){nx.Rotate(angle,rotation);ny.Rotate(angle,rotation);nz.Rotate(angle,rotation);}
   cosine=std::max(-1.,std::min(1.,direction.Dot(nz)));phi=std::atan2(direction.Dot(ny),direction.Dot(nx));
  }else{cosine=0.;phi=0.;}
  const double native_com=utils::ComputeFullQELPXSec(interaction.get(),nuclear,&model,cosine,phi,binding,binding_mode,0.,false);const double value=angular_physical?native_com/q2_slope:0.;const auto limits=interaction->PhaseSpace().Q2Lim();const auto &lepton=interaction->Kine().FSLeptonP4();const auto &recoil=interaction->Kine().HadSystP4();
  const double mi=PDGLibrary::Instance()->Find(hit)->Mass();TLorentzVector on_hit(target->HitNucP4().Vect(),std::sqrt(mi*mi+target->HitNucP4().Vect().Mag2()));const auto qt=recoil-on_hit;
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite native rate");
  out<<"{\"probe\":"<<probe<<",\"a\":"<<a<<",\"z\":"<<z<<",\"energy\":"<<energy<<",\"requested_q2\":"<<requested_q2<<",\"beam_phi\":"<<beam_phi<<",\"q2_slope\":"<<q2_slope<<",\"native_com_value\":"<<native_com<<",\"angular_physical\":"<<angular_physical<<",\"momentum\":["<<px<<','<<py<<','<<pz<<"],\"removal_input\":"<<removal<<",\"radius\":"<<radius<<",\"cosine\":"<<cosine<<",\"phi\":"<<phi<<",\"binding_mode\":"<<quote(mode)<<",\"nucleus_mass\":"<<nucleus<<",\"remnant_mass\":"<<remnant<<",\"isobar_mass\":"<<isobar<<",\"kf_initial\":"<<nuclear->LocalFermiMomentum(*target,hit,radius)<<",\"kf_final\":"<<nuclear->LocalFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius)<<",\"pauli_kf\":"<<blocker->GetFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius)<<",\"bound_energy\":"<<bound_energy<<",\"bound_removal\":"<<binding<<",\"value\":"<<value<<",\"q2\":"<<interaction->Kine().Q2()<<",\"q2_tilde\":"<<-qt.Mag2()<<",\"q0_tilde\":"<<qt.E()<<",\"q2_limits\":["<<limits.min<<','<<limits.max<<"],\"lepton\":";p4(out,lepton);out<<",\"recoil\":";p4(out,recoil);out<<",\"delta_factor\":"<<(lepton.E()>0?utils::EnergyDeltaFunctionSolutionQEL(*interaction):0.)<<"}\n";
  if(++count%100==0){out.flush();std::cout<<"Nuclear COM progress "<<count<<" states\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");out.flush();std::cout<<"Nuclear COM completed "<<count<<" states\n";std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
