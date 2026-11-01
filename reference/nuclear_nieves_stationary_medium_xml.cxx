// Isolated fixed-state Nieves actual-provider observer and linked contraction.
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
template<class Tag,typename Tag::type Member>struct PrivateMember{friend typename Tag::type private_member(Tag){return Member;}};
struct TableTag{using type=std::map<int,KF_t> FermiMomentumTable::*;friend type private_member(TableTag);};
template struct PrivateMember<TableTag,&FermiMomentumTable::fKFSets>;
struct PauliLocalTag{using type=bool PauliBlocker::*;friend type private_member(PauliLocalTag);};
template struct PrivateMember<PauliLocalTag,&PauliBlocker::fLFG>;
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
 double plocal=lepton.P(),factor=1.;
 if(model.fCoulomb){const double local=lepton.E()-(nu?1:-1)*vc;
  if(local-ml<=0.||lepton.E()-ml<=std::abs(vc))return 0.;
  plocal=std::sqrt(local*local-ml*ml);factor=plocal*local/(lepton.P()*lepton.E());}
 double q0=recoil.E()-hit.E();if(model.fQvalueShifter)q0+=q0*model.fQvalueShifter->Shift(event);
 if(q0<=0.&&target.IsNucleus()&&!free)return 0.;
 const TVector3 transfer=model.fCoulomb?probe.Vect()-plocal*lepton.Vect()*(1./lepton.P()):probe.Vect()-lepton.Vect();
 TVector3 axis=(transfer.Cross(TVector3(0,0,1))).Unit();double angle=TVector3(0,0,1).Angle(transfer);
 if(transfer.Perp()==0.&&transfer.Z()<0.){axis=TVector3(0,1,0);angle=constants::kPi;}
 if(axis.Mag()>=controls::kASmallNum){probe.Rotate(angle,axis);hit.Rotate(angle,axis);lepton.Rotate(angle,axis);}
 const TLorentzVector qt(0,0,transfer.Mag(),q0);if(-qt.Mag2()<=controls::kASmallNum)return 0.;
 event.KinePtr()->SetQ2(-qt.Mag2());model.fFormFactors.Calculate(&event);event.KinePtr()->SetQ2(q2physical);
 const double contraction=model.LmunuAnumu(probe,hit,lepton,qt,(mi+mf)/2,nu,target,free);
 double value=constants::kGF2*model.fCos8c2/(32*constants::kPi2*hit.E()*probe.E()*recoil.E()*lepton.E())*factor*contraction;
 value*=utils::EnergyDeltaFunctionSolutionQEL(event);value*=model.fXSecCCScale;value*=target.HitNucPdg()==2212?target.Z():target.N();return value;
}
#include "nuclear_nieves_stationary_native.h"
int main(int argc,char **argv)try{
 if(argc<13)throw std::runtime_error("nuclear_nieves_stationary_medium_xml INPUT OUTPUT DO_PAULI 1 RMAX_MODE R0 SCALE 0 LFG|BR Default|SuSA 0 RELTOL [XML_KEY=DOUBLE ...]");if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");unsetenv("GXMLPATH");
 gsl_set_error_handler_off();const double reltol=std::stod(argv[12]);if(!std::isfinite(reltol)||reltol<=0||reltol>=.1)throw std::runtime_error("Invalid native tolerance");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::string provider_name=argv[9],requested_table=argv[10];const bool do_coulomb=std::stoi(argv[11]);
 if((provider_name!="LFG"&&provider_name!="BR")||(requested_table!="Default"&&requested_table!="SuSA"))throw std::runtime_error("Unknown provider/table; fallback forbidden");
 const std::string provider_algorithm=provider_name=="LFG"?"genie::LocalFGM":"genie::FGMBodekRitchie";
 std::map<std::string,double> table_overrides;
 const bool do_pauli=std::stoi(argv[3]),do_rpa=std::stoi(argv[4]);const std::string rmode=argv[5];const double r0=std::stod(argv[6]),scale=std::stod(argv[7]),default_shift=std::stod(argv[8]);
 if((rmode!="VertexGenerator"&&rmode!="Nieves")||!std::isfinite(r0)||r0<=0||!std::isfinite(scale)||!std::isfinite(default_shift))throw std::runtime_error("Invalid Coulomb fixture controls");
 if(!do_rpa||do_coulomb||default_shift!=0.)throw std::runtime_error("Stationary medium profile requires RPA and excludes Coulomb/Qvalue shift");
 auto *shifter_cfg=AlgConfigPool::Instance()->FindRegistry("genie::QvalueShifter","Default");if(!shifter_cfg)throw std::runtime_error("Missing shift registry");shifter_cfg->UnLock();shifter_cfg->InhibitItemLocks();shifter_cfg->Set("QvalueShiftDefault",default_shift);
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=13;i<argc;++i){std::string s=argv[i];auto eq=s.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Bad override");const std::string key=s.substr(0,eq);const double value=std::stod(s.substr(eq+1));if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");
 if(key.rfind("KF@",0)==0)table_overrides[key]=value;
 else if(key.rfind("QvalueShift@Pdg=",0)==0)throw std::runtime_error("Target Qvalue override excluded");
 else if(key.rfind("BBA07-",0)==0||key=="AnomMagnMoment-N"||key=="AnomMagnMoment-P"||key=="QEL-Ma"||key=="QEL-FA0"||key=="CabibboAngle"||key=="QEL-CC-XSecScale")tunable->Set(key,value);
 else throw std::runtime_error("Unsupported override key");}tunable->RestoreItemLocks();tunable->Lock();shifter_cfg->RestoreItemLocks();shifter_cfg->Lock();
 auto *base=AlgFactory::Instance()->GetAlgorithm("genie::NievesQELCCPXSec","Dipole");Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("DoPauliBlocking",do_pauli);cfg.Set("RPA",do_rpa);cfg.Set("Coulomb",do_coulomb);cfg.Set("IntegralNuclearModel",RgAlg(provider_algorithm,"Default"));cfg.Set("FermiMomentumTable",requested_table);cfg.Set("RmaxMode",rmode);cfg.Set("NUCL-R0",r0);cfg.Set("CoulombScale",scale);cfg.Set("QvalueShifterAlg",RgAlg("genie::QvalueShifter","Default"));cfg.Set("PrintDebugData",false);cfg.RestoreItemLocks();cfg.Lock();NievesQELCCPXSec model;model.Configure(cfg);
 if(model.fCompareNievesTensors||model.fCoulomb!=do_coulomb||model.fRPA!=do_rpa||model.fDoPauliBlocking!=do_pauli||model.fR0!=r0||model.fCoulombScale!=scale||!model.fQvalueShifter||model.fCoulombRmaxMode!=(rmode=="Nieves"?kMatchNieves:kMatchVertexGeneratorRmax))throw std::runtime_error("Actual configured selector mismatch");
 auto *nuclear=dynamic_cast<const NuclearModelI*>(model.SubAlg("IntegralNuclearModel"));auto *blocker=dynamic_cast<const PauliBlocker*>(model.SubAlg("PauliBlockerAlg"));if(!nuclear||!blocker)throw std::runtime_error("Missing nuclear services");
 const auto global_pauli_id=AlgConfigPool::Instance()->GlobalParameterList()->GetAlg("NuclearModel");
 const auto* global_pauli=dynamic_cast<const NuclearModelI*>(AlgFactory::Instance()->GetAlgorithm(global_pauli_id.name,global_pauli_id.config));
 if(!global_pauli)throw std::runtime_error("Missing actual global Pauli provider");
 const bool pauli_lfg=global_pauli->ModelType(Target())==kNucmLocalFermiGas;
 if((blocker->*private_member(PauliLocalTag{}))!=pauli_lfg||!pauli_lfg)throw std::runtime_error("This derivative profile requires the actual global LocalFGM Pauli branch");
 const bool lfg=nuclear->ModelType(Target())==kNucmLocalFermiGas;
 if(nuclear->Id().Name()!=provider_algorithm||nuclear->Id().Config()!="Default"||lfg!=(provider_name=="LFG")||model.fLFG!=lfg)throw std::runtime_error("Actual provider/empty-target branch mismatch");
 const std::string table_name=requested_table;auto*table=const_cast<FermiMomentumTable*>(FermiMomentumTablePool::Instance()->GetTable(table_name));
 if(!table||(!lfg&&model.fKFTable!=table))throw std::runtime_error("Actual Nieves table pointer mismatch");
 auto&entries=table->*private_member(TableTag{});if(entries.empty())throw std::runtime_error("Empty table outside observer profile");
 for(const auto&override:table_overrides){const auto colon=override.first.find(':');if(colon==std::string::npos)throw std::runtime_error("Malformed table cell");
  const int key=std::stoi(override.first.substr(3,colon-3));const auto field=override.first.substr(colon+1);auto entry=entries.find(key);
  if(entry==entries.end()||override.second<0||(field!="p"&&field!="n"))throw std::runtime_error("Unsupported table cell/value");
  if(field=="p")entry->second.p=override.second;else entry->second.n=override.second;
 }
 std::ofstream out(argv[2]);std::ifstream in(argv[1]);out<<std::setprecision(17)<<"{\"registry\":";registry(out,model.GetConfig());auto *ff=model.SubAlg("FormFactorsAlg");out<<",\"ff_registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());out<<",\"shifter_registry\":";registry(out,model.fQvalueShifter->GetConfig());out<<",\"resolved_r0\":"<<model.fR0<<",\"resolved_scale\":"<<model.fCoulombScale<<",\"resolved_rmax_mode\":"<<quote(rmode)<<",\"alpha\":"<<constants::kAem;out<<",\"nuclear_registry\":";registry(out,nuclear->GetConfig());out<<",\"pauli_registry\":";registry(out,blocker->GetConfig());out<<",\"masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"pauli_global_provider\":"<<quote(global_pauli_id.name)<<",\"pauli_global_config\":"<<quote(global_pauli_id.config)<<",\"pauli_lfg_empty_target\":true,\"pauli_global_registry\":";registry(out,global_pauli->GetConfig());out<<",\"provider\":"<<quote(nuclear->Id().Name())<<",\"provider_config\":"<<quote(nuclear->Id().Config())<<",\"resolved_coulomb\":"<<(model.fCoulomb?"true":"false")<<",\"resolved_rpa\":"<<(model.fRPA?"true":"false")<<",\"resolved_pauli\":"<<(model.fDoPauliBlocking?"true":"false")<<",\"print_debug_data\":false,\"table_entries\":{";first=true;
 for(const auto&entry:entries){if(!first)out<<',';first=false;out<<quote(std::to_string(entry.first))<<":["<<entry.second.p<<','<<entry.second.n<<']';}
 out<<"},\"lindhard_lfg_empty_target\":"<<(lfg?"true":"false")<<",\"lindhard_table_name\":"<<quote(table_name)<<",\"native_small\":"<<controls::kASmallNum<<",\"gf\":"<<constants::kGF<<",\"pion_mass\":"<<constants::kPionMass<<",\"average_nucleon_mass\":"<<constants::kNucleonMass<<",\"pauli_hbarc\":"<<constants::kLightSpeed*constants::kPlankConstant/units::fermi<<",\"q2_min\":"<<controls::kMinQ2Limit<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int probe,a,z;double energy,px,py,pz,removal,radius,cosine,phi;std::string mode;size_t count=0;
 while(in>>probe>>a>>z>>energy>>px>>py>>pz>>removal>>radius>>cosine>>phi>>mode){
  if(px!=0||py!=0||pz!=0||mode=="OnShell"||!std::isfinite(energy)||energy<=0||!std::isfinite(removal)||!std::isfinite(radius)||radius<0)throw std::runtime_error("Outside stationary nuclear profile");
  if(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16)throw std::runtime_error("Unsupported probe");const int hit=probe>0?2112:2212;const int ion=1000000000+10000*z+10*a;
  std::unique_ptr<Interaction> interaction(Interaction::QELCC(ion,hit,probe,energy));auto *target=interaction->InitState().TgtPtr();target->SetHitNucPosition(radius);interaction->KinePtr()->SetQ2(0.);nuclear->SetMomentum3(TVector3(px,py,pz));nuclear->SetRemovalEnergy(removal);
  auto mass=[](int a,int z){auto *p=PDGLibrary::Instance()->Find(1000000000+10000*z+10*a);return p?p->Mass():0.;};const double nucleus=target->Mass(),remnant=mass(a-1,z-(hit==2212)),isobar=mass(a,z+(probe>0?1:-1));
  if((mode=="UseGroundStateRemnant"&&remnant<=0)||(mode=="ValenciaStyleQValue"&&isobar<=0))throw std::runtime_error("Required native nuclear mass missing");
  const auto binding_mode=utils::StringToQELBindingMode(mode);double binding=0.;utils::BindHitNucleon(*interaction,*nuclear,binding,binding_mode);const double bound_energy=target->HitNucP4().E();
  const double value=utils::ComputeFullQELPXSec(interaction.get(),nuclear,&model,cosine,phi,binding,binding_mode,0.,false);const auto limits=interaction->PhaseSpace().Q2Lim();const auto &lepton=interaction->Kine().FSLeptonP4();const auto &recoil=interaction->Kine().HadSystP4();
  const double mi=PDGLibrary::Instance()->Find(hit)->Mass();TLorentzVector on_hit(target->HitNucP4().Vect(),std::sqrt(mi*mi+target->HitNucP4().Vect().Mag2()));const auto qt=recoil-on_hit;
  const double vc=0.,public_bridge=at_potential(*interaction,model,vc),selected_shift=model.fQvalueShifter->Shift(*interaction);if(selected_shift!=0.)throw std::runtime_error("Actual selected Qvalue shift is not zero");
  const double upper=rmode=="Nieves"?(a>20?std::pow(a,.35)+9.25*.54:std::sqrt(20.)*1.75):3*r0*std::pow(a,1./3.);const double current=std::min(radius,upper);
  double potentials[2]={0.,0.},values[2]={value,value},errors[2]={0.,0.};int statuses[2]={0,0};
  if(!std::isfinite(value))throw std::runtime_error("Nonfinite native rate");
  const double hbarc=constants::kLightSpeed*constants::kPlankConstant/units::fermi;const double rho=utils::nuclear::Density(radius,a);const double kfi=lfg?std::pow(3*constants::kPi2*rho*(hit==2212?z:a-z),1./3.)*hbarc:table->FindClosestKF(ion,hit);const double kff=lfg?std::pow(3*constants::kPi2*rho*(hit==2212?a-z:z),1./3.)*hbarc:table->FindClosestKF(ion,interaction->RecoilNucleonPdg());
  const double expected_pauli=std::pow(3*constants::kPi2*rho*(hit==2212?a-z:z),1./3.)*hbarc;
  const double actual_pauli=blocker->GetFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius);
  if(!std::isfinite(actual_pauli)||std::abs(actual_pauli-expected_pauli)>3e-15*std::max(1.,std::abs(expected_pauli)))throw std::runtime_error("Actual local Pauli momentum mismatch");
  out<<"{\"native_vcr\":"<<vc<<",\"public_bridge\":"<<public_bridge<<",\"selected_shift\":"<<selected_shift<<",\"rmax\":"<<upper<<",\"potential_projection\":[";
  for(int irule=0;irule<2;++irule){if(irule)out<<',';out<<"{\"potential\":"<<potentials[irule]<<",\"density\":"<<values[irule]<<",\"error\":"<<errors[irule]<<",\"status\":"<<statuses[irule]<<"}";}out<<"],\"probe\":"<<probe<<",\"a\":"<<a<<",\"z\":"<<z<<",\"energy\":"<<energy<<",\"momentum\":["<<px<<','<<py<<','<<pz<<"],\"removal_input\":"<<removal<<",\"radius\":"<<radius<<",\"cosine\":"<<cosine<<",\"phi\":"<<phi<<",\"binding_mode\":"<<quote(mode)<<",\"nucleus_mass\":"<<nucleus<<",\"remnant_mass\":"<<remnant<<",\"isobar_mass\":"<<isobar<<",\"kf_initial\":"<<nuclear->LocalFermiMomentum(*target,hit,radius)<<",\"kf_final\":"<<nuclear->LocalFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius)<<",\"pauli_kf\":"<<blocker->GetFermiMomentum(*target,interaction->RecoilNucleonPdg(),radius)<<",\"lindhard_kf_initial\":"<<kfi<<",\"lindhard_kf_final\":"<<kff<<",\"assume_free\":"<<(interaction->TestBit(kIAssumeFreeNucleon)?"true":"false")<<",\"bound_energy\":"<<bound_energy<<",\"bound_removal\":"<<binding<<",\"value\":"<<value<<",\"q2\":"<<interaction->Kine().Q2()<<",\"uncorrected_q2_tilde\":"<<-qt.Mag2()<<",\"unshifted_q0_tilde\":"<<qt.E()<<",\"q2_limits\":["<<limits.min<<','<<limits.max<<"],\"lepton\":";p4(out,lepton);out<<",\"recoil\":";p4(out,recoil);out<<",\"delta_factor\":"<<(lepton.E()>0?utils::EnergyDeltaFunctionSolutionQEL(*interaction):0.);
  const auto integral=stationary_nieves_integral(interaction.get(),nuclear,&model,binding_mode,binding,cosine,reltol);
  out<<",\"angular_integral\":"<<integral.value<<",\"angular_error\":"<<integral.error<<",\"angular_status\":"<<integral.status<<",\"angular_calls\":"<<integral.calls<<",\"angular_panels\":"<<integral.panels<<",\"relative_tolerance\":"<<reltol<<",\"phi_values\":[";
  for(unsigned i=0;i<4;++i){if(i)out<<',';out<<integral.phi_values[i];}out<<"]}\n";out.flush();
  std::cout<<"Stationary Nieves angular state "<<(count+1)<<" calls "<<integral.calls<<" status "<<integral.status<<std::endl;
  if(++count%100==0){out.flush();std::cout<<"Nieves fixed-state progress "<<count<<" states\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Input/output failure");out.flush();std::cout<<"Nieves fixed-state completed "<<count<<" states\n";std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
