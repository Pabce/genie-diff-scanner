// Development-only native Nieves provider/table dependency observer.
// Existing members are accessed without changing source, layout, or ABI.
#include <cmath>
#include <fstream>
#include <iostream>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Units.h"
#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#include "Physics/NuclearState/FermiMomentumTablePool.h"
#include "Physics/QuasiElastic/XSection/NievesQELCCPXSec.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
template<class Tag,typename Tag::type Member>struct PrivateMember{friend typename Tag::type private_member(Tag){return Member;}};
struct PolarizationTag{using type=void(NievesQELCCPXSec::*)(TLorentzVector,double,double,bool,bool,int,int,int,int,bool,double&,double&,double&,double&,double&,double&,bool)const;friend type private_member(PolarizationTag);};
template struct PrivateMember<PolarizationTag,&NievesQELCCPXSec::CNCTCLimUcalc>;
struct LocalTag{using type=bool NievesQELCCPXSec::*;friend type private_member(LocalTag);};
template struct PrivateMember<LocalTag,&NievesQELCCPXSec::fLFG>;
struct TablePointerTag{using type=const FermiMomentumTable* NievesQELCCPXSec::*;friend type private_member(TablePointerTag);};
template struct PrivateMember<TablePointerTag,&NievesQELCCPXSec::fKFTable>;
struct TableTag{using type=std::map<int,KF_t> FermiMomentumTable::*;friend type private_member(TableTag);};
template struct PrivateMember<TableTag,&FermiMomentumTable::fKFSets>;
int main(int argc,char**argv)try{
 if(argc<5)throw std::runtime_error("nuclear_nieves_fermi INPUT NEW_OUTPUT LFG|BR Default|SuSA [KF@PDG:p|n=VALUE ...]");
 if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 const std::string provider=argv[3],table_name=argv[4];
 if((provider!="LFG"&&provider!="BR")||(table_name!="Default"&&table_name!="SuSA"))throw std::runtime_error("Unknown provider/table; fallback prohibited");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*base=AlgFactory::Instance()->GetAlgorithm("genie::NievesQELCCPXSec","Dipole");if(!base)throw std::runtime_error("Native Nieves unavailable");
 const std::string algorithm=provider=="LFG"?"genie::LocalFGM":"genie::FGMBodekRitchie";
 Registry cfg(base->GetConfig());cfg.UnLock();cfg.InhibitItemLocks();cfg.Set("IntegralNuclearModel",RgAlg(algorithm,"Default"));cfg.Set("FermiMomentumTable",table_name);cfg.Set("PrintDebugData",false);cfg.RestoreItemLocks();cfg.Lock();
 NievesQELCCPXSec model;model.Configure(cfg);
 auto*nuclear=dynamic_cast<const NuclearModelI*>(model.SubAlg("IntegralNuclearModel"));if(!nuclear||nuclear->Id().Name()!=algorithm)throw std::runtime_error("Resolved provider mismatch");
 const bool local=model.*private_member(LocalTag{});
 if(local!=(provider=="LFG")||local!=(nuclear->ModelType(Target())==kNucmLocalFermiGas))throw std::runtime_error("Actual empty-target branch mismatch");
 auto*table=const_cast<FermiMomentumTable*>(FermiMomentumTablePool::Instance()->GetTable(table_name));if(!table)throw std::runtime_error("Missing table");
 if(!local&&(model.*private_member(TablePointerTag{}))!=table)throw std::runtime_error("Actual Nieves table pointer mismatch");
 auto&entries=table->*private_member(TableTag{});if(entries.empty())throw std::runtime_error("Empty table outside observer profile");
 for(int i=5;i<argc;++i){const std::string arg=argv[i];const auto eq=arg.rfind('='),colon=arg.find(':');if(arg.rfind("KF@",0)!=0||eq==std::string::npos||colon==std::string::npos||colon>=eq)throw std::runtime_error("Malformed table override");
  const int key=std::stoi(arg.substr(3,colon-3));const auto field=arg.substr(colon+1,eq-colon-1);const double value=std::stod(arg.substr(eq+1));auto entry=entries.find(key);
  if(entry==entries.end()||!std::isfinite(value)||value<0||(field!="p"&&field!="n"))throw std::runtime_error("Unsupported table cell/value");
  if(field=="p")entry->second.p=value;else entry->second.n=value;
 }
 const double hbarc=constants::kLightSpeed*constants::kPlankConstant/units::fermi;
 std::ifstream in(argv[1]);std::ofstream out(argv[2]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::NievesQELCCPXSec/Dipole\",\"provider\":"<<quote(nuclear->Id().Name())<<",\"provider_config\":"<<quote(nuclear->Id().Config())<<",\"lfg_empty_target\":"<<(local?"true":"false")<<",\"table_name\":"<<quote(table_name)<<",\"table_active\":"<<(local?"false":"true")<<",\"hbarc\":"<<hbarc<<",\"pion_mass\":"<<constants::kPionMass<<",\"registry\":";registry(out,model.GetConfig());out<<",\"nuclear_registry\":";registry(out,nuclear->GetConfig());out<<",\"table_entries\":{";bool first=true;
 for(const auto&entry:entries){if(!first)out<<',';first=false;out<<quote(std::to_string(entry.first))<<":["<<entry.second.p<<','<<entry.second.n<<']';}
 out<<"},\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int a,z,sign;double radius,q,dq,m;unsigned count=0;
 while(in>>a>>z>>sign>>radius>>q>>dq>>m){
  if(a<4||z<1||z>=a||(sign!=1&&sign!=-1)||!std::isfinite(radius+q+dq+m)||radius<0||!(dq>std::abs(q)&&m>0))throw std::runtime_error("Invalid polarization row");
  const int hit=sign>0?2112:2212,ion=1000000000+10000*z+10*a;double cn=1,ct=1,cl=1,im=0,t0=0,r00=0;
  (model.*private_member(PolarizationTag{}))(TLorentzVector(0,0,dq,q),m,radius,sign>0,true,ion,a,z,a-z,hit==2212,cn,ct,cl,im,t0,r00,false);
  const double density=utils::nuclear::Density(radius,a),rho=a*density,rho0=a*utils::nuclear::Density(0,a);
  const double k1=local?std::pow(3*constants::kPi2*density*(hit==2212?z:a-z),1./3.)*hbarc:table->FindClosestKF(ion,hit);
  const double k2=local?std::pow(3*constants::kPi2*density*(hit==2212?a-z:z),1./3.)*hbarc:table->FindClosestKF(ion,hit==2212?2112:2212);
  int key=0;if(!local){if(entries.count(ion))key=ion;else{int best=9999;for(const auto&entry:entries){const int dz=std::abs((entry.first/10000)%1000-z);if(dz<best){best=dz;key=entry.first;}}}}
  if(!std::isfinite(cn+ct+cl+im+t0+r00))throw std::runtime_error("Nonfinite native polarization");
  out<<"{\"a\":"<<a<<",\"z\":"<<z<<",\"sign\":"<<sign<<",\"radius\":"<<radius<<",\"q0\":"<<q<<",\"momentum\":"<<dq<<",\"mass\":"<<m<<",\"density\":"<<rho<<",\"central_density\":"<<rho0<<",\"kf_initial\":"<<k1<<",\"kf_final\":"<<k2<<",\"symmetric_kf\":"<<std::pow(1.5*constants::kPi2*rho,1./3.)*hbarc<<",\"selected_table_key\":"<<key<<",\"coefficients\":["<<cn<<','<<ct<<','<<cl<<"],\"imaginary\":"<<im<<",\"t0\":"<<t0<<",\"r00\":"<<r00<<"}\n";
  out.flush();if(++count%32==0)std::cout<<"Nieves provider dependency rows "<<count<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"Nieves provider dependency complete "<<count<<std::endl;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
