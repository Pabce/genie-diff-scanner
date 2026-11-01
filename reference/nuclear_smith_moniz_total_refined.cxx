// Developing complete native Smith-Moniz density projection.
// Linked public Q2/nu support and density; fixed-rule and literal Integral distinct.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>
#include <algorithm>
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

struct ResidualTag {using type=double SmithMonizUtils::*;friend type private_member(ResidualTag);};
template struct PrivateMember<ResidualTag, &SmithMonizUtils::m_rnu>;
using Rule=std::vector<std::pair<double,double>>;
Rule gauss(int n){
 Rule result;
 for(int i=0;i<n;++i){
  double z=std::cos(M_PI*(i+.75)/(n+.5)),derivative=0.;
  for(int j=0;j<40;++j){
   double a=1,b=0;
   for(int k=1;k<=n;++k){double c=b;b=a;a=((2*k-1)*z*b-(k-1)*c)/k;}
   derivative=n*(z*a-b)/(z*z-1);const double next=z-a/derivative;
   if(std::abs(next-z)<2e-16){z=next;break;}z=next;
  }
  result.emplace_back((z+1)/2,1/((1-z*z)*derivative*derivative));
 }
 return result;
}

void number(std::ostream& out,double value){if(std::isfinite(value))out<<value;else out<<"null";}
int main(int argc,char**argv)try{
 if(argc<3)throw std::runtime_error("nuclear_smith_moniz INPUT NEW_OUTPUT [XML_KEY=VALUE ...]");
 if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto *tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 std::map<std::string,double> table_overrides;
 for(int i=3;i<argc;++i){std::string arg=argv[i];auto eq=arg.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Malformed override");auto key=arg.substr(0,eq),value=arg.substr(eq+1);
  if(key.rfind("KF@",0)==0){double x=std::stod(value);if(!std::isfinite(x)||x<=0)throw std::runtime_error("Invalid table override");table_overrides[key]=x;}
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
 int a,z,probe,mode,qorder,nuorder;double energy;unsigned count=0;
 while(in>>a>>z>>probe>>energy>>mode>>qorder>>nuorder){
  if(a<4||z<1||z>=a||(abs(probe)!=12&&abs(probe)!=14&&abs(probe)!=16)||!std::isfinite(energy)||energy<=0||mode<0||mode>1||qorder<2||qorder>2048||nuorder<2||nuorder>256)throw std::runtime_error("Unsupported full-total request");
  const int hit=probe>0?2112:2212,final=probe>0?2212:2112,ion=1000000000+z*10000+a*10;
  std::unique_ptr<Interaction>s(Interaction::QELCC(ion,hit,probe,energy));
  utility->SetInteraction(s.get());const auto&target=s->InitState().Tgt();
  const double mi=target.HitNucMass(),mf=PDGLibrary::Instance()->Find(final)->Mass(),er=utility->GetBindingEnergy(),kf=utility->GetFermiMomentum();
  if(!model->ValidProcess(s.get())||!(mi>er&&kf>0))throw std::runtime_error("Invalid resolved interaction");
  const double native_threshold=utility->E_nu_thr_SM();
  if(!(energy>native_threshold))throw std::runtime_error("Pilot requires strictly above native threshold");
  const auto qbounds=utility->Q2QES_SM_lim();
  if(!(qbounds.min>0&&qbounds.max>qbounds.min))throw std::runtime_error("Nonregular native Q2 range");
  out<<"{\"a\":"<<a<<",\"z\":"<<z<<",\"probe\":"<<probe<<",\"hit\":"<<hit<<",\"energy\":"<<energy<<",\"mode\":"<<mode<<",\"qorder\":"<<qorder<<",\"nuorder\":"<<nuorder
     <<",\"initial_mass\":"<<mi<<",\"final_mass\":"<<mf<<",\"target_mass\":"<<target.Mass()<<",\"lepton_mass\":"<<s->FSPrimLepton()->Mass()<<",\"residual_mass\":"<<utility->*private_member(ResidualTag{})
     <<",\"resolved_fermi_momentum\":"<<kf<<",\"resolved_binding_energy\":"<<er<<",\"species_count\":"<<(hit==2212?target.Z():target.N())<<",\"valid_process\":true,\"native_threshold\":"<<native_threshold
     <<",\"native_q2_limits\":["<<qbounds.min<<','<<qbounds.max<<"],\"owning_native_integral\":"<<(mode==0?"true":"false")<<",\"nodes\":[";
  long double total=0.;bool first_node=true;unsigned long calls=0;
  if(mode==0)total=model->Integral(s.get());
  else{
   const auto qr=gauss(qorder),vr=gauss(nuorder);const double span=std::log(qbounds.max/qbounds.min);
   const double ef=std::sqrt(mi*mi+kf*kf),u=ef-er,kk=u*u-mf*mf,dd=ef*ef-kk;
   for(const auto&qn:qr){
    const double q=qbounds.min*std::exp(span*qn.first),qw=span*q*qn.second;
    auto limits=utility->vQES_SM_lim(q);
    if(!(limits.max>limits.min&&limits.min>0&&q+2*limits.min*er-er*er>0))throw std::runtime_error("Nonregular native transfer interval");
    std::vector<double>edges={limits.min,limits.max};
    auto append=[&](double value){if(value>limits.min&&value<limits.max)edges.push_back(value);};
    const double floor=ef-mi,pzero=(q+mf*mf-(mi-er)*(mi-er))/(2*(mi-er));
    append(floor);if(pzero>=floor)append(pzero);
    if(kk>=0){const double cc=(kf*kf-kk-q)/2,root=std::sqrt(kk*(cc*cc+dd*q));
     for(double candidate:{(ef*cc-root)/dd,(ef*cc+root)/dd})if(candidate>=0&&candidate<=floor)append(candidate);}
    std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
    for(size_t panel=1;panel<edges.size();++panel){
     for(const auto&vn:vr){
      const double nu=edges[panel-1]+(edges[panel]-edges[panel-1])*vn.first;
      const double weight=qw*(edges[panel]-edges[panel-1])*vn.second;
      s->KinePtr()->SetQ2(q);s->KinePtr()->SetKV(kKVv,nu);
      const double value=model->XSec(s.get(),kPSQ2vfE);
      if(!std::isfinite(value)||value<0)throw std::runtime_error("Invalid native ordinate");
      if(!first_node)out<<',';first_node=false;
      out<<'['<<q<<','<<nu<<','<<weight<<','<<value<<']';total+=(long double)weight*value;++calls;
     }
    }
    if(calls%1024<256)std::cout<<"Smith-Moniz full rule progress "<<count+1<<" calls "<<calls<<std::endl;
   }
  }
  out<<"],\"native_calls\":"<<calls<<",\"value\":";number(out,(double)total);out<<",\"measure\":\"dQ2_dnu_GeV^-2_per_nucleus\",\"numerical_profile\":"<<quote(mode==0?"literal_owning_Integral_diagnostic":"public_native_2D_density_logQ2_unsplit_outer_independent_Gauss")<<"}\n";out.flush();
  std::cout<<"Smith-Moniz full total checkpoint "<<++count<<" completed "<<qorder<<" x "<<nuorder<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");out.flush();std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
