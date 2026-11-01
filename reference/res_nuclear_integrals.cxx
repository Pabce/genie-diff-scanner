// Development-only stationary nuclear RES native total and numerical-status observer.
// Derived from reference/res_nuclear.cxx; GENIE source is unchanged.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include "Math/IntegratorMultiDim.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Utils/XSecSplineList.h"
#include "Physics/Resonance/XSection/ReinSehgalRESXSecWithCacheFast.h"
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/Interaction/SppChannel.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Physics/NuclearState/FermiMomentumTablePool.h"
#include "Physics/NuclearState/NuclearUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
// Explicit instantiation exposes only the loaded table for this test process.
// AddTableEntry uses map::insert and cannot perturb an existing XML entry.
template<class Tag, typename Tag::type Member> struct PrivateMember {
 friend typename Tag::type private_member(Tag) { return Member; }
};
struct TableTag {
 using type = std::map<int, KF_t> FermiMomentumTable::*;
 friend type private_member(TableTag);
};
template struct PrivateMember<TableTag, &FermiMomentumTable::fKFSets>;
struct BoolParameterTag {
 using type = bool (Algorithm::*)(const RgKey&,bool&,bool) const;
 friend type private_member(BoolParameterTag);
};
template struct PrivateMember<BoolParameterTag, &Algorithm::GetParam<bool>>;
void number(std::ostream& out,double x) { if(std::isfinite(x))out<<x;else out<<"null"; }
int main(int argc,char**argv)try {
 if(argc<4)throw std::runtime_error("usage: res_nuclear_integrals RS|BSKLN INPUT OUTPUT [KEY=VALUE ...]");
 const std::string family=argv[1];
 if(family!="RS"&&family!="BSKLN")throw std::runtime_error("Unknown family");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=AlgConfigPool::Instance()->CommonList("Param","Tunable");reg->UnLock();reg->InhibitItemLocks();
 std::map<std::string,double> table_overrides;
 const std::set<std::string> numeric={"RES-Zeta","RES-Omega","RES-Ma","RES-Mv","Wcut","MaxNWidthForN0Res","MaxNWidthForN2Res","MaxNWidthForGNRes","RES-CC-XSecScale","RES-NC-XSecScale","RES-EM-XSecScale","CKM-Vud","WeinbergAngle","GVCAL-Cv3","GVCAL-Cv4","GVCAL-Cv51","GVCAL-Cv52","RES-CA50","GAcII","RES-Mb","FermiConstant","FineStructureConstant","MK-fPi","QEL-FA0","QEL-Ma","MK-Frho0","MK-NonResBkg-VWmin","MK-NonResBkg-VWmax","MK-NonResBkg-V0","MK-NonResBkg-V1","MK-NonResBkg-V2","MK-NonResBkg-V3","Mass-rho770","MK-WMax","AnomMagnMoment-P","AnomMagnMoment-N","EL-Mv","Galster-Gen-p","gsl-relative-tolerance"};
 for(int i=4;i<argc;++i){
  const std::string arg=argv[i];const auto pos=arg.rfind('=');if(pos==std::string::npos)throw std::runtime_error("Missing override value");
  const auto key=arg.substr(0,pos),value=arg.substr(pos+1);
  if(key.rfind("KF@",0)==0)table_overrides[key]=std::stod(value);
  else if(key=="UsePauliBlockingForRES"||key=="RFG-UseParametrization")reg->Set(key,std::stoi(value)!=0);
  else if(key=="FermiMomentumTable")reg->Set(key,value);
  else if(key=="gsl-max-eval")reg->Set(key,std::stoi(value));
  else if(numeric.count(key))reg->Set(key,std::stod(value));
  else throw std::runtime_error("Unknown override");
 }
 reg->RestoreItemLocks();reg->Lock();
 const std::string algorithm=family=="RS"?"genie::ReinSehgalRESPXSec":family=="BSKLN"?"genie::BergerSehgalRESPXSec2014":"genie::MKSPPPXSec2020";
 const auto*model=AlgFactory::Instance()->GetAlgorithm(algorithm,"WithPauliBlock");const auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);
 if(!xs)throw std::runtime_error("Missing model");if(!XSecSplineList::Instance()->IsEmpty())throw std::runtime_error("Native spline state must be empty");const auto&r=model->GetConfig();
 const auto table_name=r.GetString("FermiMomentumTable");
 // This pinned profile exports only the two known XML tables. GetTable would
 // otherwise silently return Default for an unknown requested name.
 if(table_name!="Default"&&table_name!="SuSA")throw std::runtime_error("Unknown named Fermi table; native fallback is outside this profile");
 bool pauli=false,parameterized=false;
 if(!(model->*private_member(BoolParameterTag{}))("UsePauliBlockingForRES",pauli,true)
    ||!(model->*private_member(BoolParameterTag{}))("RFG-UseParametrization",parameterized,true))throw std::runtime_error("Unresolved required nuclear control");
 auto*table=const_cast<FermiMomentumTable*>(FermiMomentumTablePool::Instance()->GetTable(table_name));
 if(!table)throw std::runtime_error("Missing resolved Fermi table");auto& entries=table->*private_member(TableTag{});
 for(const auto& item:table_overrides){
  const auto colon=item.first.find(':');if(colon==std::string::npos)throw std::runtime_error("Bad table override");
  const int pdg=std::stoi(item.first.substr(3,colon-3));auto it=entries.find(pdg);if(it==entries.end())throw std::runtime_error("Table override entry absent");
  const auto species=item.first.substr(colon+1);if(species=="p")it->second.p=item.second;else if(species=="n")it->second.n=item.second;else throw std::runtime_error("Bad table species");
 }
 const char* names[]={"P33(1232)","S11(1535)","D13(1520)","S11(1650)","D13(1700)","D15(1675)","S31(1620)","D33(1700)","P11(1440)","P33(1600)","P13(1720)","F15(1680)","P31(1910)","P33(1920)","F35(1905)","F37(1950)","P11(1710)","F17(1970)"};
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"family\":"<<quote(family)<<",\"algorithm\":"<<quote(algorithm)<<",\"config\":\"WithPauliBlock\",\"registry\":";registry(out,r);
 out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"constants\":{\"fermi_constant\":"<<constants::kGF<<",\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"photon_test\":"<<constants::kPhotontest<<'}';
 out<<",\"resonances\":[";
 const double n0=r.Exists("MaxNWidthForN0Res")?r.GetDouble("MaxNWidthForN0Res"):6.,n2=r.Exists("MaxNWidthForN2Res")?r.GetDouble("MaxNWidthForN2Res"):2.,ng=r.Exists("MaxNWidthForGNRes")?r.GetDouble("MaxNWidthForGNRes"):4.;
 for(int i=0;i<18;++i){if(i)out<<',';auto res=utils::res::FromString(names[i]);out<<"{\"name\":"<<quote(names[i])<<",\"mass\":"<<utils::res::Mass(res)<<",\"width\":"<<utils::res::Width(res)<<",\"norm\":"<<utils::res::BWNorm(res,n0,n2,ng)<<",\"branching\":"<<SppChannel::BranchingRatio(res)<<",\"angular_momentum\":"<<utils::res::AngularMom(res)<<",\"cj\":"<<utils::res::Cjsgn_plus(res)<<",\"ds\":"<<utils::res::Dsgn(res)<<'}';}
 out<<']';
 if(family=="MK"){
  out<<",\"providers\":{";bool provider_first=true;
  for(auto name:{"CCFormFactorsAlg","EMFormFactorsAlg"}){if(!provider_first)out<<',';provider_first=false;auto*ff=model->SubAlg(name);out<<quote(name)<<":{\"algorithm\":"<<quote(ff->Id().Name())<<",\"config\":"<<quote(ff->Id().Config())<<",\"registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());if(std::string(name)=="CCFormFactorsAlg"){out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());}out<<'}';}
  out<<'}';
 }

 out<<",\"resolved_controls\":{\"UsePauliBlockingForRES\":"<<(pauli?"true":"false")<<",\"RFG-UseParametrization\":"<<(parameterized?"true":"false")<<"},\"table_name\":"<<quote(table_name)<<",\"table_fallback_allowed\":false,\"table\":{";bool first=true;for(const auto&kv:entries){if(!first)out<<',';first=false;out<<quote(std::to_string(kv.first))<<":["<<kv.second.p<<','<<kv.second.n<<']';}
 out<<"},\"masses\":{";first=true;for(int pdg:{11,13,15,111,211,-211,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"charged_pion_constant\":"<<constants::kPionMass<<",\"resolved_xml\":{";
 first=true;for(auto name:{"CommonParam.xml","ReinSehgalRESPXSec.xml","BergerSehgalRESPXSec2014.xml","MKSPPPXSec2020.xml","ReinSehgalRESXSecFast.xml","SPPXSec.xml","FermiMomentumTables.xml","MKFFCC.xml","MKFFEM.xml","GalsterELFormFactorsModel.xml","DipoleAxialFormFactorModel.xml"}){
  const auto path=utils::xml::GetXMLFilePath(name);if(path.empty())continue;if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(path);
 }
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";

 int a,z,hit,probe,current,index,dimension,skip;double energy,w,q2,ctp,phi;size_t count=0;
 while(in>>a>>z>>hit>>probe>>current>>index>>energy>>w>>q2>>ctp>>phi>>dimension>>skip){
  if(a<1||z<0||z>a||!std::isfinite(energy)||energy<=0||w<=0||q2<0)throw std::runtime_error("Invalid row");
  const int target=1000000000+10000*z+10*a;
  std::unique_ptr<Interaction> state(current?Interaction::RESNC(target,hit,probe,energy):Interaction::RESCC(target,hit,probe,energy));
  KinePhaseSpace_t phase=kPSWQ2fE;
  if(family=="MK"){
   if(index<1||index>14||(dimension!=3&&dimension!=4))throw std::runtime_error("Bad MK channel/measure");
   auto ch=static_cast<SppChannel_t>(index);const int nuc=SppChannel::FinStateNucleon(ch),pion=SppChannel::FinStatePion(ch);
   if(SppChannel::InitStateNucleon(ch)!=hit)throw std::runtime_error("Mismatched hit nucleon");
   state->ProcInfoPtr()->Set(kScSinglePion,current?kIntWeakNC:kIntWeakCC);
   state->ExclTagPtr()->SetNNucleons(nuc==2212,nuc==2112);state->ExclTagPtr()->SetNPions(pion==211,pion==111,pion==-211);
   phase=dimension==3?kPSWQ2ctpfE:kPSWQ2ctpphipfE;
  }else{if(index<0||index>17||(dimension!=2&&dimension!=0))throw std::runtime_error("Bad resonance/measure");state->ExclTagPtr()->SetResonance(utils::res::FromString(names[index]));}
  if(skip){state->SetBit(kISkipProcessChk);state->SetBit(kISkipKinematicChk);}
  state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q2);state->KinePtr()->SetKV(kKVctp,ctp);state->KinePtr()->SetKV(kKVphip,phi);
  const bool process=xs->ValidProcess(state.get()),kinematics=xs->ValidKinematics(state.get());
  double value=0,free=NAN,observer=NAN,error=NAN;int status=-999;unsigned int evaluations=0,maxeval=0;double tolerance=NAN;
  if(dimension==0){
   if(skip)throw std::runtime_error("Total profile forbids skip bits");
   value=xs->Integral(state.get());
   if(kinematics || state->PhaseSpace().IsAboveThreshold()){
    auto integrator=model->SubAlg("XSec-Integrator")->GetConfig();
    if(integrator.GetStringDef("gsl-integration-type","adaptive")!="adaptive")throw std::runtime_error("Observer requires native adaptive integrator");
    tolerance=integrator.GetDoubleDef("gsl-relative-tolerance",.01);maxeval=integrator.GetIntDef("gsl-max-eval",100000);
    utils::gsl::d2XSecRESFast_dWQ2_E function(xs,state.get());
    ROOT::Math::IntegratorMultiDim ig(ROOT::Math::IntegrationMultiDim::kADAPTIVE,0,tolerance,maxeval);
    ig.SetFunction(function);const double lower[]={0.,0.},upper[]={1.,1.};const double unit=1E-38*units::cm2;
    observer=ig.Integral(lower,upper)*unit;error=ig.Error()*unit;status=ig.Status();evaluations=ig.GetIntegrator()->NEval();
   }else{observer=0.;error=0.;status=0;}
  }else{value=xs->XSec(state.get(),phase);state->SetBit(kIAssumeFreeNucleon);free=xs->XSec(state.get(),phase);}

  const auto&t=state->InitState().Tgt();double kf=table->FindClosestKF(target,hit);
  if(a>=6&&parameterized)kf=utils::nuclear::FermiMomentumForIsoscalarNucleonParametrization(t)*std::pow(2.*(hit==2212?z:a-z)/a,1./3);
  out<<"{\"value\":";number(out,value);out<<",\"free_value\":";number(out,free);out<<",\"ratio\":";number(out,free!=0?value/free:NAN);
  out<<",\"observer_value\":";number(out,observer);out<<",\"observer_error\":";number(out,error);out<<",\"observer_status\":"<<status<<",\"observer_evaluations\":"<<evaluations<<",\"observer_max_evaluations\":"<<maxeval<<",\"observer_relative_tolerance\":";number(out,tolerance);
  out<<",\"kf\":"<<kf<<",\"hit_mass\":"<<t.HitNucMass()<<",\"valid_process\":"<<(process?"true":"false")<<",\"valid_kinematics\":"<<(kinematics?"true":"false")<<"}\n";
  if(++count%1000==0){out.flush();std::cout<<"Nuclear RES "<<count<<" rows\n"<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"Nuclear RES complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
