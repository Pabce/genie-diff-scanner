// Development-only native nuclear RES densities and complete elementary input metadata.
// Derived from reference/res_nuclear.cxx; GENIE source is unchanged.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <set>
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
// Independent Legendre recurrence/Newton construction, no Python/JAX table input.
std::vector<std::pair<double,double>> gauss(int n){
 if(n<2||n>128)throw std::runtime_error("Orders must be 2..128");
 std::vector<std::pair<double,double>> rule(n);
 for(int i=0;i<(n+1)/2;++i){
  long double z=std::cos(acosl(-1.L)*(i+.75L)/(n+.5L)),p=0,dp=0;
  for(int iteration=0;iteration<100;++iteration){
   long double a=1,b=0;
   for(int j=1;j<=n;++j){long double c=b;b=a;a=((2*j-1)*z*b-(j-1)*c)/j;}
   p=a;dp=n*(z*a-b)/(z*z-1);long double next=z-p/dp;
   if(fabsl(next-z)<1e-19L){z=next;break;}z=next;
  }
  double weight=2/((1-z*z)*dp*dp);rule[i]={-double(z),weight};rule[n-1-i]={double(z),weight};
 }
 return rule;
}

int main(int argc,char**argv)try {
 if(argc<4)throw std::runtime_error("usage: res_nuclear_mk_integrals MK INPUT OUTPUT [KEY=VALUE ...]");
 const std::string family=argv[1];
 if(family!="MK")throw std::runtime_error("Unknown family");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=AlgConfigPool::Instance()->CommonList("Param","Tunable");reg->UnLock();reg->InhibitItemLocks();
 std::map<std::string,double> table_overrides;
 const std::set<std::string> numeric={"RES-Zeta","RES-Omega","RES-Ma","RES-Mv","Wcut","MaxNWidthForN0Res","MaxNWidthForN2Res","MaxNWidthForGNRes","RES-CC-XSecScale","RES-NC-XSecScale","RES-EM-XSecScale","CKM-Vud","WeinbergAngle","GVCAL-Cv3","GVCAL-Cv4","GVCAL-Cv51","GVCAL-Cv52","RES-CA50","GAcII","RES-Mb","FermiConstant","FineStructureConstant","MK-fPi","QEL-FA0","QEL-Ma","MK-Frho0","MK-NonResBkg-VWmin","MK-NonResBkg-VWmax","MK-NonResBkg-V0","MK-NonResBkg-V1","MK-NonResBkg-V2","MK-NonResBkg-V3","Mass-rho770","MK-WMax","AnomMagnMoment-P","AnomMagnMoment-N","EL-Mv","Galster-Gen-p"};
 for(int i=4;i<argc;++i){
  const std::string arg=argv[i];const auto pos=arg.rfind('=');if(pos==std::string::npos)throw std::runtime_error("Missing override value");
  const auto key=arg.substr(0,pos),value=arg.substr(pos+1);
  if(key.rfind("KF@",0)==0)table_overrides[key]=std::stod(value);
  else if(key=="UsePauliBlockingForRES"||key=="RFG-UseParametrization")reg->Set(key,std::stoi(value)!=0);
  else if(key=="FermiMomentumTable")reg->Set(key,value);
  else if(numeric.count(key))reg->Set(key,std::stod(value));
  else throw std::runtime_error("Unknown override");
 }
 reg->RestoreItemLocks();reg->Lock();
 const std::string algorithm=family=="RS"?"genie::ReinSehgalRESPXSec":family=="BSKLN"?"genie::BergerSehgalRESPXSec2014":"genie::MKSPPPXSec2020";
 const auto*model=AlgFactory::Instance()->GetAlgorithm(algorithm,"WithPauliBlock");const auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);
 if(!xs)throw std::runtime_error("Missing model");const auto&r=model->GetConfig();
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


 int a,z,hit,probe,current,channel,wo,qo,co,mode;double energy;size_t count=0;
 while(in>>a>>z>>hit>>probe>>current>>channel>>energy>>wo>>qo>>co>>mode){
  if(a<1||z<0||z>a||!std::isfinite(energy)||energy<=0||(mode!=6&&mode!=7))throw std::runtime_error("Invalid row");
  const bool supported=mode==7,cc=current==0;
  if(!cc&&!supported)throw std::runtime_error("Literal native NC total geometry is undefined");
  auto ch=static_cast<SppChannel_t>(channel);
  if(SppChannel::InitStateNucleon(ch)!=hit)throw std::runtime_error("Hit/channel mismatch");
  const int target=1000000000+10000*z+10*a,nuc=SppChannel::FinStateNucleon(ch),pion=SppChannel::FinStatePion(ch);
  std::unique_ptr<Interaction> state(cc?Interaction::RESCC(target,hit,probe,energy):Interaction::RESNC(target,hit,probe,energy));
  state->ProcInfoPtr()->Set(kScSinglePion,cc?kIntWeakCC:kIntWeakNC);
  state->ExclTagPtr()->SetNNucleons(nuc==2212,nuc==2112);state->ExclTagPtr()->SetNPions(pion==211,pion==111,pion==-211);
  if(!supported){state->SetBit(kISkipProcessChk);state->SetBit(kISkipKinematicChk);}
  const auto wr=gauss(wo),qr=gauss(qo),cr=gauss(co);
  const auto&ir=model->SubAlg("XSec-Integrator")->GetConfig();
  const double wcut=ir.Exists("Wcut")?ir.GetDouble("Wcut"):-1.;
  const auto&tgt=state->InitState().Tgt();double kf=table->FindClosestKF(target,hit);
  if(a>=6&&parameterized)kf=utils::nuclear::FermiMomentumForIsoscalarNucleonParametrization(tgt)*std::pow(2.*(hit==2212?z:a-z)/a,1./3);
  const double mass=(PDGLibrary::Instance()->Find(2212)->Mass()+PDGLibrary::Instance()->Find(2112)->Mass())/2;
  const double mpi=(PDGLibrary::Instance()->Find(111)->Mass()+PDGLibrary::Instance()->Find(211)->Mass()+PDGLibrary::Instance()->Find(-211)->Mass())/3;
  double value=0;size_t evaluations=0,panels=0;
  if(energy>=state->PhaseSpace().Threshold_SPP_iso()){
   auto limits=state->PhaseSpace().WLim_SPP_iso();double lo=limits.min,hi=limits.max;
   if(wcut>=lo)hi=std::min(hi,wcut);
   const double modelcut=r.Exists("MK-WMax")?r.GetDouble("MK-WMax"):-1.;
   if(supported&&modelcut>=lo)hi=std::min(hi,modelcut);
   if(hi>lo){
    std::vector<double> edges={lo,hi,r.Exists("MK-NonResBkg-VWmin")?r.GetDouble("MK-NonResBkg-VWmin"):1.3,r.Exists("MK-NonResBkg-VWmax")?r.GetDouble("MK-NonResBkg-VWmax"):1.6};
    for(auto name:names)edges.push_back(utils::res::Mass(utils::res::FromString(name)));
    for(double&x:edges)x=std::min(hi,std::max(lo,x));std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
    for(size_t panel=1;panel<edges.size();++panel){
     const double left=edges[panel-1],right=edges[panel];if(right<=left)continue;++panels;
     for(auto wn:wr){const double t=(wn.first+1)/2,W=left+(right-left)*(1-std::cos(M_PI*t))/2,jw=(right-left)*M_PI*std::sin(M_PI*t)*wn.second/4;
      state->KinePtr()->SetW(W);auto limitsq=state->PhaseSpace().Q2Lim_W_SPP_iso();const double qlo=(!cc&&supported)?0.:limitsq.min,qhi=limitsq.max;
      std::vector<double> qedges{qlo,qhi};
      if(pauli&&a>1){
       const double epi=(W*W-mass*mass+mpi*mpi)/(2*W),rad=epi*epi-mpi*mpi;
       if(rad>0){const double momentum=std::sqrt(rad);
        for(double rhs:{2*kf-momentum,2*kf+momentum})if(rhs>=0){
         const double root=-(W*W+mass*mass)+2*W*std::sqrt(mass*mass+rhs*rhs);
         if(root>qlo&&root<qhi)qedges.push_back(root);
        }
       }
      }
      std::sort(qedges.begin(),qedges.end());qedges.erase(std::unique(qedges.begin(),qedges.end()),qedges.end());
      for(size_t qi=1;qi<qedges.size();++qi){
       const double sl=std::sqrt(qedges[qi-1]),sh=std::sqrt(qedges[qi]);
       for(auto qn:qr){const double sq=sl+(sh-sl)*(qn.first+1)/2,jq=sq*(sh-sl)*qn.second;state->KinePtr()->SetQ2(sq*sq);
        for(auto cn:cr){state->KinePtr()->SetKV(kKVctp,cn.first);value+=jw*jq*cn.second*xs->XSec(state.get(),kPSWQ2ctpfE);++evaluations;}
       }
      }
     }
     std::cout<<"Nuclear MK row "<<count<<" W panel "<<panel<<'/'<<edges.size()-1<<" native calls "<<evaluations<<'\n'<<std::flush;
    }
   }
  }
  out<<"{\"geometry_profile\":"<<quote(supported?"stationary_supported_blocked_3D_analytic_NC_Q2min_zero":"stationary_native_CC_fresh_blocked_3D_integrand")<<",\"orders\":["<<wo<<','<<qo<<','<<co<<"],\"value\":";number(out,value);
  out<<",\"integration_error\":null,\"finite\":"<<(std::isfinite(value)?"true":"false")<<",\"evaluations\":"<<evaluations<<",\"w_panels\":"<<panels<<",\"integrator_wcut\":"<<wcut<<",\"kf\":"<<kf<<",\"valid_process\":"<<(xs->ValidProcess(state.get())?"true":"false")<<"}\n";
  ++count;out.flush();
 }

 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"Nuclear MK quadrature complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
