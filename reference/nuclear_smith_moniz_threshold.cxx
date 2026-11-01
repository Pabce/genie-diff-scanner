// Independent Smith-Moniz threshold observer with refined linked-gap roots.
// Default public threshold retained separately. Development-only
// cached-scalar input hooks qualify low-level derivatives, separately from XML
// table/removal overrides. No native source, ABI or process-wide PDG mutation.
#include <cmath>
#include <limits>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Conventions/Constants.h"
#include "Physics/QuasiElastic/XSection/SmithMonizQELCCPXSec.h"
#include "Physics/QuasiElastic/XSection/SmithMonizUtils.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Physics/NuclearState/FermiMomentumTablePool.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
// Development-only access to existing table storage; no source, object-layout
// or ABI mutation. Only this isolated observer process receives overrides.
template<class Tag, typename Tag::type Member> struct PrivateMember {
 friend typename Tag::type private_member(Tag) { return Member; }
};
struct TableTag {
 using type = std::map<int, KF_t> FermiMomentumTable::*;
 friend type private_member(TableTag);
};
template struct PrivateMember<TableTag, &FermiMomentumTable::fKFSets>;
struct Tag_E_nu {using type=double SmithMonizUtils::*;friend type private_member(Tag_E_nu);};
template struct PrivateMember<Tag_E_nu, &SmithMonizUtils::E_nu>;
struct Tag_m_ini {using type=double SmithMonizUtils::*;friend type private_member(Tag_m_ini);};
template struct PrivateMember<Tag_m_ini, &SmithMonizUtils::m_ini>;
struct Tag_m_fin {using type=double SmithMonizUtils::*;friend type private_member(Tag_m_fin);};
template struct PrivateMember<Tag_m_fin, &SmithMonizUtils::m_fin>;
struct Tag_m_tar {using type=double SmithMonizUtils::*;friend type private_member(Tag_m_tar);};
template struct PrivateMember<Tag_m_tar, &SmithMonizUtils::m_tar>;
struct Tag_m_lep {using type=double SmithMonizUtils::*;friend type private_member(Tag_m_lep);};
template struct PrivateMember<Tag_m_lep, &SmithMonizUtils::m_lep>;
struct Tag_m_rnu {using type=double SmithMonizUtils::*;friend type private_member(Tag_m_rnu);};
template struct PrivateMember<Tag_m_rnu, &SmithMonizUtils::m_rnu>;
struct Tag_P_Fermi {using type=double SmithMonizUtils::*;friend type private_member(Tag_P_Fermi);};
template struct PrivateMember<Tag_P_Fermi, &SmithMonizUtils::P_Fermi>;
struct Tag_E_BIN {using type=double SmithMonizUtils::*;friend type private_member(Tag_E_BIN);};
template struct PrivateMember<Tag_E_BIN, &SmithMonizUtils::E_BIN>;
struct Tag_mm_ini {using type=double SmithMonizUtils::*;friend type private_member(Tag_mm_ini);};
template struct PrivateMember<Tag_mm_ini, &SmithMonizUtils::mm_ini>;
struct Tag_mm_fin {using type=double SmithMonizUtils::*;friend type private_member(Tag_mm_fin);};
template struct PrivateMember<Tag_mm_fin, &SmithMonizUtils::mm_fin>;
struct Tag_mm_tar {using type=double SmithMonizUtils::*;friend type private_member(Tag_mm_tar);};
template struct PrivateMember<Tag_mm_tar, &SmithMonizUtils::mm_tar>;
struct Tag_mm_lep {using type=double SmithMonizUtils::*;friend type private_member(Tag_mm_lep);};
template struct PrivateMember<Tag_mm_lep, &SmithMonizUtils::mm_lep>;
struct Tag_mm_rnu {using type=double SmithMonizUtils::*;friend type private_member(Tag_mm_rnu);};
template struct PrivateMember<Tag_mm_rnu, &SmithMonizUtils::mm_rnu>;


struct Gap1Tag {using type=double(SmithMonizUtils::*)(double,double)const;friend type private_member(Gap1Tag);};
template struct PrivateMember<Gap1Tag, &SmithMonizUtils::Q2lim1_SM>;
struct Gap2Tag {using type=double(SmithMonizUtils::*)(double)const;friend type private_member(Gap2Tag);};
template struct PrivateMember<Gap2Tag, &SmithMonizUtils::Q2lim2_SM>;

struct MinimumTag {using type=double(SmithMonizUtils::*)(double)const;friend type private_member(MinimumTag);};
template struct PrivateMember<MinimumTag, &SmithMonizUtils::QEL_EnuMin_SM>;
struct Minimum {double value,q;int branch;};
std::pair<double,double> cm(const SmithMonizUtils&u,double energy){
 const double mt=u.*private_member(Tag_m_tar{}),ml=u.*private_member(Tag_m_lep{}),w=u.*private_member(Tag_m_rnu{})+u.*private_member(Tag_m_fin{});
 const double ss=mt*mt+2*energy*mt,root=std::sqrt(ss),en=(ss-mt*mt)/(2*root),el=(ss+ml*ml-w*w)/(2*root),pl=std::sqrt(std::max(0.,el*el-ml*ml));
 return {2*en*(el-pl)-ml*ml,2*en*(el+pl)-ml*ml};
}
// Derivative-free golden minimization calls the linked native gap. Exact
// endpoints are evaluated separately; no DMINFC midpoint law is imported.
Minimum minimum(const SmithMonizUtils&u,double energy,int iterations){
 auto bounds=cm(u,energy);double a=bounds.first,b=bounds.second;
 const double ratio=(std::sqrt(5.)-1.)/2.;
 auto gap=[&](double q){return (u.*private_member(Gap1Tag{}))(q,energy);};
 double c=b-ratio*(b-a),d=a+ratio*(b-a),fc=gap(c),fd=gap(d);
 for(int i=0;i<iterations;++i){if(fc<fd){b=d;d=c;fd=fc;c=b-ratio*(b-a);fc=gap(c);}else{a=c;c=d;fc=fd;d=a+ratio*(b-a);fd=gap(d);}}
 Minimum result{gap(bounds.first),bounds.first,0};
 const double upper=gap(bounds.second),middle=(a+b)/2.,value=gap(middle);
 if(upper<result.value)result={upper,bounds.second,1};
 if(value<result.value)result={value,middle,2};
 if(!std::isfinite(result.value))throw std::runtime_error("Nonfinite refined native gap");
 return result;
}
struct Refined {double threshold,base,nuclear,bound;Minimum min;bool corrected;};
Refined refined(const SmithMonizUtils&u,int iterations){
 const double mi=u.*private_member(Tag_m_ini{}),mf=u.*private_member(Tag_m_fin{}),mt=u.*private_member(Tag_m_tar{}),ml=u.*private_member(Tag_m_lep{}),mr=u.*private_member(Tag_m_rnu{}),k=u.*private_member(Tag_P_Fermi{}),er=u.*private_member(Tag_E_BIN{});
 const double effective=std::sqrt(mi*mi+k*k)-er,b=effective*effective-k*k;
 const double en=((ml+mr+mf)*(ml+mr+mf)-mt*mt)/2/mt;
 const double eb=((ml+mf)*(ml+mf)-mi*mi-er*er+2*er*std::sqrt(mi*mi+k*k))/2/(effective+k);
 const double base=std::max(en,eb);
 if(!(mr+mf>mt&&mt>effective&&b>0&&base>0&&base<50))throw std::runtime_error("Outside endothermic bracket profile");
 const bool corrected=minimum(u,base,iterations).value>0;
 double answer=base;
 if(corrected){
  if(!(minimum(u,50,iterations).value<0))throw std::runtime_error("Refined native root not bracketed");
  double low=base,high=50;
  for(int i=0;i<iterations;++i){double mid=(low+high)/2;if(minimum(u,mid,iterations).value>0)low=mid;else high=mid;}
  answer=(low+high)/2;
 }
 return {answer,base,en,eb,minimum(u,answer,iterations),corrected};
}
void number(std::ostream& out,double value){if(std::isfinite(value))out<<value;else out<<"null";}
int main(int argc,char**argv)try{
 if(argc<3)throw std::runtime_error("nuclear_smith_moniz INPUT NEW_OUTPUT [XML_KEY=VALUE ...]");
 if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 std::map<std::string,double> table_overrides, state_deltas;
 for(int i=3;i<argc;++i){std::string arg=argv[i];auto eq=arg.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Malformed override");auto key=arg.substr(0,eq),value=arg.substr(eq+1);
  if(key.rfind("Delta:",0)==0){double x=std::stod(value);if(!std::isfinite(x))throw std::runtime_error("Invalid scalar delta");state_deltas[key.substr(6)]=x;}
  else if(key.rfind("KF@",0)==0){double x=std::stod(value);if(!std::isfinite(x)||x<=0)throw std::runtime_error("Invalid table override");table_overrides[key]=x;}
  else if(key=="FermiMomentumTable"){if(value!="Default"&&value!="SuSA")throw std::runtime_error("Unknown table name; native fallback forbidden in observer");tunable->Set(key,value);}
  else if(key=="RFG-UseParametrization"){if(value!="0"&&value!="1")throw std::runtime_error("Expected boolean0/1");tunable->Set(key,value=="1");}
  else{double x=std::stod(value);if(!std::isfinite(x))throw std::runtime_error("Nonfinite override");tunable->Set(key,x);}
 }
 tunable->RestoreItemLocks();tunable->Lock();
 auto *model=dynamic_cast<const SmithMonizQELCCPXSec*>(AlgFactory::Instance()->GetAlgorithm("genie::SmithMonizQELCCPXSec","Dipole"));
 if(!model)throw std::runtime_error("Smith-Moniz model unavailable");
 auto *utility=const_cast<SmithMonizUtils*>(dynamic_cast<const SmithMonizUtils*>(model->SubAlg("sm_utils_algo")));
 if(!utility)throw std::runtime_error("Resolved utility unavailable");
 const auto resolved_table=utility->GetConfig().GetString("FermiMomentumTable");
 if(resolved_table!="Default"&&resolved_table!="SuSA")throw std::runtime_error("Unqualified inherited Fermi table selector");
 auto*table=const_cast<FermiMomentumTable*>(FermiMomentumTablePool::Instance()->GetTable(resolved_table));
 if(!table)throw std::runtime_error("Resolved Fermi table unavailable");auto&entries=table->*private_member(TableTag{});
 for(const auto&item:table_overrides){
  const auto colon=item.first.find(':');if(colon==std::string::npos)throw std::runtime_error("Malformed table override");
  int pdg=std::stoi(item.first.substr(3,colon-3));auto found=entries.find(pdg);if(found==entries.end())throw std::runtime_error("Requested table cell absent");
  auto species=item.first.substr(colon+1);if(species=="p")found->second.p=item.second;else if(species=="n")found->second.n=item.second;else throw std::runtime_error("Invalid table species");
 }
 const auto*ff=model->SubAlg("FormFactorsAlg");
 std::ofstream out(argv[2]);std::ifstream in(argv[1]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::SmithMonizQELCCPXSec/Dipole\",\"registry\":";registry(out,model->GetConfig());
 out<<",\"utility_registry\":";registry(out,utility->GetConfig());out<<",\"ff_registry\":";registry(out,ff->GetConfig());
 out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());
 out<<",\"fermi_table_name\":"<<quote(resolved_table)<<",\"table_fallback_allowed\":false,\"table_entries\":{";bool first=true;
 for(const auto&item:entries){if(!first)out<<',';first=false;out<<quote(std::to_string(item.first))<<":["<<item.second.p<<','<<item.second.n<<']';}out<<'}';
 out<<",\"gf\":"<<constants::kGF<<",\"mean_nucleon_mass\":"<<constants::kNucleonMass<<",\"w_mass\":"<<constants::kMw<<",\"pion_mass\":"<<constants::kPionMass<<",\"final_fermi_temperature\":0.01,\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int a,z,probe;double energy,q2;unsigned count=0;
 std::map<std::string,double SmithMonizUtils::*> inputs={
  {"energy",private_member(Tag_E_nu{})},
  {"initial_mass",private_member(Tag_m_ini{})},
  {"final_mass",private_member(Tag_m_fin{})},
  {"target_mass",private_member(Tag_m_tar{})},
  {"lepton_mass",private_member(Tag_m_lep{})},
  {"residual_mass",private_member(Tag_m_rnu{})},
  {"fermi_momentum",private_member(Tag_P_Fermi{})},
  {"binding_energy",private_member(Tag_E_BIN{})}};
 for(const auto& delta:state_deltas)if(!inputs.count(delta.first))throw std::runtime_error("Unknown scalar input");
 while(in>>a>>z>>probe>>energy>>q2){
  if(a<4||z<1||z>=a||(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16)||!std::isfinite(energy)||energy<=0||!std::isfinite(q2)||q2<=0)throw std::runtime_error("Unsupported nuclear row");
  const int hit=probe>0?2112:2212,ion=1000000000+z*10000+a*10;
  std::unique_ptr<Interaction>s(Interaction::QELCC(ion,hit,probe,energy));s->KinePtr()->SetQ2(q2);utility->SetInteraction(s.get());
  out<<"{\"a\":"<<a<<",\"z\":"<<z<<",\"probe\":"<<probe<<",\"q2\":"<<q2<<",\"state_before\":{";
  bool first=true;for(const auto& entry:inputs){if(!first)out<<',';first=false;out<<quote(entry.first)<<':';number(out,utility->*entry.second);}
  for(const auto& delta:state_deltas)utility->*inputs.at(delta.first)+=delta.second;
  utility->*private_member(Tag_mm_ini{})=std::pow(utility->*private_member(Tag_m_ini{}),2);
  utility->*private_member(Tag_mm_fin{})=std::pow(utility->*private_member(Tag_m_fin{}),2);
  utility->*private_member(Tag_mm_tar{})=std::pow(utility->*private_member(Tag_m_tar{}),2);
  utility->*private_member(Tag_mm_lep{})=std::pow(utility->*private_member(Tag_m_lep{}),2);
  utility->*private_member(Tag_mm_rnu{})=std::pow(utility->*private_member(Tag_m_rnu{}),2);
  out<<"},\"state\":{";first=true;for(const auto& entry:inputs){if(!first)out<<',';first=false;out<<quote(entry.first)<<':';number(out,utility->*entry.second);}
  const double kf=utility->GetFermiMomentum(),eb=utility->GetBindingEnergy(),mi=utility->*private_member(Tag_m_ini{});
  const double ee=std::sqrt(kf*kf+mi*mi)-eb;
  if(!(kf>0&&eb>=0&&ee>0&&ee*ee>kf*kf))throw std::runtime_error("Outside regular nuclear branch");
  const double threshold=utility->E_nu_thr_SM();const double applied_energy=utility->*private_member(Tag_E_nu{});
  if(!(applied_energy>threshold))throw std::runtime_error("Observer requires above native threshold; no fatal branch substitution");
  const auto coarse=refined(*utility,80),fine=refined(*utility,120);
  out<<"},\"native_threshold\":";number(out,threshold);
  out<<",\"refined_coarse\":";number(out,coarse.threshold);
  out<<",\"refined_fine\":";number(out,fine.threshold);
  out<<",\"analytic_nuclear\":";number(out,fine.nuclear);
  out<<",\"analytic_bound\":";number(out,fine.bound);
  out<<",\"refined_minimum_q2\":";number(out,fine.min.q);
  out<<",\"refined_minimum_gap\":";number(out,fine.min.value);
  out<<",\"refined_minimum_branch\":"<<fine.min.branch;
  out<<",\"native_DMINFC_at_refined\":";number(out,(utility->*private_member(MinimumTag{}))(fine.threshold));
  out<<",\"refined_minimum_at_default\":";number(out,minimum(*utility,threshold,120).value);
  out<<",\"refined_corrected\":"<<(fine.corrected?"true":"false");
  out<<",\"valid_process\":"<<(model->ValidProcess(s.get())?"true":"false")<<",\"globally_allowed_phase_space_asserted\":false}\n";
  out.flush();std::cout<<"Smith-Moniz refined threshold row "<<++count<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");out.flush();std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
