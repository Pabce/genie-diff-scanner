// Isolated fixed-state Nieves Coulomb/Qvalue observer and linked contraction.
// Header-only development access; no GENIE source, layout or ABI mutation.
// Native QELUtils binding and COM transform; no sampling or source edits.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <complex>
#include <map>
#include <Math/Integrator.h>
#include <Math/IFunction.h>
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
#include "Physics/NuclearState/NuclearUtils.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Physics/NuclearState/FermiMomentumTablePool.h"
#include "Physics/QuasiElastic/XSection/QELUtils.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Physics/QuasiElastic/XSection/QELFormFactors.h"
#include "Physics/Common/QvalueShifter.h"
#define private public
#include "Physics/QuasiElastic/XSection/NievesQELCCPXSec.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void p4(std::ostream&out,const TLorentzVector&v){out<<'['<<v.Px()<<','<<v.Py()<<','<<v.Pz()<<','<<v.E()<<']';}
// This narrow adapter repeats only XSec's coordinate/prefactor glue and calls
// linked native form factors, contraction, support and energy-delta services.
// Public XSec at its actual vcr is checked against this path for every state.
double at_potential(Interaction& event,const NievesQELCCPXSec& model,double vc){
 const auto& target=event.InitState().Tgt();const auto& kine=event.Kine();
 const double ml=event.FSPrimLepton()->Mass(),mf=event.RecoilNucleon()->Mass(),mi=target.HitNucMass();
 const auto limits=event.PhaseSpace().Q2Lim();const double q2physical=kine.Q2();
 if(event.InitState().CMEnergy()<ml+mf||kine.FSLeptonP4().E()<=ml||q2physical<limits.min||q2physical>limits.max)return 0.;
 if(!model.ValidProcess(&event)||!model.ValidKinematics(&event))return 0.;
 const bool free=event.TestBit(kIAssumeFreeNucleon),nu=event.InitState().ProbePdg()>0;
 TLorentzVector hit(target.HitNucP4().Vect(),std::sqrt(mi*mi+target.HitNucP4().Vect().Mag2()));
 std::unique_ptr<TLorentzVector> temp(event.InitState().GetProbeP4(kRfLab));TLorentzVector probe=*temp,lepton=kine.FSLeptonP4(),recoil=kine.HadSystP4();
 if(model.fDoPauliBlocking&&target.IsNucleus()&&!free&&recoil.P()<model.fPauliBlocker->GetFermiMomentum(target,event.RecoilNucleonPdg(),target.HitNucPosition()))return 0.;
 const double local=lepton.E()-(nu?1:-1)*vc;
 if(local-ml<=0.||lepton.E()-ml<=std::abs(vc))return 0.;
 const double plocal=std::sqrt(local*local-ml*ml),factor=plocal*local/(lepton.P()*lepton.E());
 double q0=recoil.E()-hit.E();if(model.fQvalueShifter)q0+=q0*model.fQvalueShifter->Shift(event);
 if(q0<=0.&&target.IsNucleus()&&!free)return 0.;
 const TVector3 transfer=probe.Vect()-plocal*lepton.Vect()*(1./lepton.P());
 TVector3 axis=(transfer.Cross(TVector3(0,0,1))).Unit();double angle=TVector3(0,0,1).Angle(transfer);
 if(transfer.Perp()==0.&&transfer.Z()<0.){axis=TVector3(0,1,0);angle=constants::kPi;}
 if(axis.Mag()>=controls::kASmallNum){probe.Rotate(angle,axis);hit.Rotate(angle,axis);lepton.Rotate(angle,axis);}
 const TLorentzVector qt(0,0,transfer.Mag(),q0);if(-qt.Mag2()<=controls::kASmallNum)return 0.;
 event.KinePtr()->SetQ2(-qt.Mag2());model.fFormFactors.Calculate(&event);event.KinePtr()->SetQ2(q2physical);
 const double contraction=model.LmunuAnumu(probe,hit,lepton,qt,(mi+mf)/2,nu,target,free);
 double value=constants::kGF2*model.fCos8c2/(32*constants::kPi2*hit.E()*probe.E()*recoil.E()*lepton.E())*factor*contraction;
 value*=utils::EnergyDeltaFunctionSolutionQEL(event);value*=model.fXSecCCScale;value*=target.HitNucPdg()==2212?target.Z():target.N();return value;
}
int main(int argc,char **argv)try{
 if(argc<9)throw std::runtime_error("nuclear_nieves_coulomb INPUT OUTPUT DO_PAULI RPA RMAX_MODE R0 SCALE QSHIFT_DEFAULT [XML_KEY=DOUBLE ...]");if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");unsetenv("GXMLPATH");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const bool do_pauli=std::stoi(argv[3]),do_rpa=std::stoi(argv[4]);const std::string rmode=argv[5];const double r0=std::stod(argv[6]),scale=std::stod(argv[7]),default_shift=std::stod(argv[8]);
 if((rmode!="VertexGenerator"&&rmode!="Nieves")||!std::isfinite(r0)||r0<=0||!std::isfinite(scale)||!std::isfinite(default_shift))throw std::runtime_error("Invalid Coulomb fixture controls");
 auto *shifter_cfg=AlgConfigPool::Instance()->FindRegistry("genie::QvalueShifter","Default");if(!shifter_cfg)throw std::runtime_error("Missing shift registry");shifter_cfg->UnLock();shifter_cfg->InhibitItemLocks();shifter_cfg->Set("QvalueShiftDefault",default_shift);
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=9;i<argc;++i){std::string s=argv[i];auto eq=s.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");const std::string key=s.substr(0,eq);const double value=std::stod(s.substr(eq+1));if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");
 if(key.rfind("QvalueShift@Pdg=",0)==0)shifter_cfg->Set(key,value);
 else if(key.rfind("BBA07-",0)==0||key=="AnomMagnMoment-N"||key=="AnomMagnMoment-P"||key=="QEL-Ma"||key=="QEL-FA0"||key=="CabibboAngle"||key=="QEL-CC-XSecScale")tunable->Set(key,value);
 else throw std::runtime_error("Unsupported override key");}tunable->RestoreItemLocks();tunable->Lock();shifter_cfg->RestoreItemLocks();shifter_cfg->Lock();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::NievesQELCCPXSec","Dipole");Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("DoPauliBlocking",do_pauli);cfg.Set("RPA",do_rpa);cfg.Set("Coulomb",true);cfg.Set("RmaxMode",rmode);cfg.Set("NUCL-R0",r0);cfg.Set("CoulombScale",scale);cfg.Set("QvalueShifterAlg",RgAlg("genie::QvalueShifter","Default"));cfg.Set("PrintDebugData",false);cfg.RestoreItemLocks();cfg.Lock();NievesQELCCPXSec model;model.Configure(cfg);
 if(!model.fCoulomb||model.fRPA!=do_rpa||model.fDoPauliBlocking!=do_pauli||model.fR0!=r0||model.fCoulombScale!=scale||!model.fQvalueShifter||model.fCoulombRmaxMode!=(rmode=="Nieves"?kMatchNieves:kMatchVertexGeneratorRmax))throw std::runtime_error("Actual configured selector mismatch");
 auto *nuclear=dynamic_cast<const NuclearModelI*>(model.SubAlg("IntegralNuclearModel"));auto *blocker=dynamic_cast<const PauliBlocker*>(model.SubAlg("PauliBlockerAlg"));if(!nuclear||!blocker)throw std::runtime_error("Missing nuclear services");
 const bool lfg=nuclear->ModelType(Target())==kNucmLocalFermiGas;if(!lfg)throw std::runtime_error("Medium profile requires actual empty-target LFG branch");const FermiMomentumTable*table=nullptr;std::string table_name="inactive";if(!lfg){table_name=model.GetConfig().GetString("FermiMomentumTable");if(table_name!="Default"&&table_name!="SuSA")throw std::runtime_error("Unknown Fermi table; no fallback allowed");table=FermiMomentumTablePool::Instance()->GetTable(table_name);if(!table)throw std::runtime_error("Missing Fermi table");}
 std::ofstream out(argv[2]);std::ifstream in(argv[1]);out<<std::setprecision(17)<<"{\"registry\":";registry(out,model.GetConfig());auto *ff=model.SubAlg("FormFactorsAlg");out<<",\"ff_registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());out<<",\"shifter_registry\":";registry(out,model.fQvalueShifter->GetConfig());out<<",\"resolved_r0\":"<<model.fR0<<",\"resolved_scale\":"<<model.fCoulombScale<<",\"resolved_rmax_mode\":"<<quote(rmode)<<",\"alpha\":"<<constants::kAem;out<<",\"nuclear_registry\":";registry(out,nuclear->GetConfig());out<<",\"pauli_registry\":";registry(out,blocker->GetConfig());out<<",\"masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"lindhard_lfg_empty_target\":"<<(lfg?"true":"false")<<",\"lindhard_table_name\":"<<quote(table_name)<<",\"native_small\":"<<controls::kASmallNum<<",\"gf\":"<<constants::kGF<<",\"pion_mass\":"<<constants::kPionMass<<",\"average_nucleon_mass\":"<<constants::kNucleonMass<<",\"pauli_hbarc\":"<<constants::kLightSpeed*constants::kPlankConstant/units::fermi<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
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
  const double value=utils::ComputeFullQELPXSec(interaction.get(),nuclear,&model,cosine,phi,binding,binding_mode,0.,false);const auto limits=interaction->PhaseSpace().Q2Lim();const auto &lepton=interaction->Kine().FSLeptonP4();const auto &recoil=interaction->Kine().HadSystP4();
  const double mi=PDGLibrary::Instance()->Find(hit)->Mass();TLorentzVector on_hit(target->HitNucP4().Vect(),std::sqrt(mi*mi+target->HitNucP4().Vect().Mag2()));const auto qt=recoil-on_hit;
  const double vc=model.vcr(target,radius),public_bridge=at_potential(*interaction,model,vc),selected_shift=model.fQvalueShifter->Shift(*interaction);
  const double upper=rmode=="Nieves"?(a>20?std::pow(a,.35)+9.25*.54:std::sqrt(20.)*1.75):3*r0*std::pow(a,1./3.);const double current=std::min(radius,upper);
  utils::gsl::wrap::NievesQELvcrIntegrand integrand(current,a,z);double potentials[2],values[2],errors[2];int statuses[2];
  for(int irule=0;irule<2;++irule){ROOT::Math::Integrator ig(integrand,ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-14,irule?1e-12:1e-10,100000);double v=0,err=0;int status=0;
   if(current>0){v+=ig.Integral(0,current);err+=ig.Error();status|=ig.Status();}if(current<upper){v+=ig.Integral(current,upper);err+=ig.Error();status|=ig.Status();}
   const double pref=-constants::kAem*4*constants::kPi*model.fhbarc*scale;potentials[irule]=pref*v;errors[irule]=std::abs(pref)*err;statuses[irule]=status;values[irule]=at_potential(*interaction,model,potentials[irule]);}
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite native rate");
  const double hbarc=constants::kLightSpeed*constants::kPlankConstant/units::fermi;const double rho=utils::nuclear::Density(radius,a);const double kfi=lfg?std::pow(3*constants::kPi2*rho*(hit==2212?z:a-z),1./3.)*hbarc:table->FindClosestKF(ion,hit);const double kff=lfg?std::pow(3*constants::kPi2*rho*(hit==2212?a-z:z),1./3.)*hbarc:table->FindClosestKF(ion,interaction->RecoilNucleonPdg());
  out<<"{\"native_vcr\":"<<vc<<",\"public_bridge\":"<<public_bridge<<",\"selected_shift\":"<<selected_shift<<",\"rmax\":"<<upper<<",\"potential_projection\":[";
  for(int irule=0;irule<2;++irule){if(irule)out<<',';out<<"{\"potential\":"<<potentials[irule]<<",\"density\":"<<values[irule]<<",\"error\":"<<errors[irule]<<",\"status\":"<<statuses[irule]<<"}";}out<<"],\"probe\":"<<probe<<",\"a\":"<<a<<",\"z\":"<<z<<",\"energy\":"<<energy<<",\"momentum\":["<<px<<','<<py<<','<<pz<<"],\"removal_input\":"<<removal<<",\"radius\":"<<radius<<",\"cosine\":"<<cosine<<",\"phi\":"<<phi<<",\"binding_mode\":"<<quote(mode)<<",\"nucleus_mass\":"<<nucleus<<",\"remnant_mass\":"<<remnant<<",\"isobar_mass\":"<<isobar<<",\"kf_initial\":"<<nuclear->LocalFermiMomentum(*target,hit,radius)<<",\"kf_final\":"<<nuclear->LocalFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius)<<",\"pauli_kf\":"<<blocker->GetFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius)<<",\"lindhard_kf_initial\":"<<kfi<<",\"lindhard_kf_final\":"<<kff<<",\"assume_free\":"<<(interaction->TestBit(kIAssumeFreeNucleon)?"true":"false")<<",\"bound_energy\":"<<bound_energy<<",\"bound_removal\":"<<binding<<",\"value\":"<<value<<",\"q2\":"<<interaction->Kine().Q2()<<",\"uncorrected_q2_tilde\":"<<-qt.Mag2()<<",\"unshifted_q0_tilde\":"<<qt.E()<<",\"q2_limits\":["<<limits.min<<','<<limits.max<<"],\"lepton\":";p4(out,lepton);out<<",\"recoil\":";p4(out,recoil);out<<",\"delta_factor\":"<<(lepton.E()>0?utils::EnergyDeltaFunctionSolutionQEL(*interaction):0.)<<"}\n";
  if(++count%100==0){out.flush();std::cout<<"Nieves fixed-state progress "<<count<<" states\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");out.flush();std::cout<<"Nieves fixed-state completed "<<count<<" states\n";std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
