// Development-only observation of linked Nieves RPA dependencies.
// Existing private members are accessed without changing native source/layout.
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Units.h"
#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Physics/QuasiElastic/XSection/NievesQELCCPXSec.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
template<class Tag,typename Tag::type Member>struct PrivateMember{friend typename Tag::type private_member(Tag){return Member;}};
struct RelTag{using type=std::complex<double>(NievesQELCCPXSec::*)(double,double,double,double,bool,std::complex<double>)const;friend type private_member(RelTag);};
template struct PrivateMember<RelTag,&NievesQELCCPXSec::relLindhard>;
struct DeltaTag{using type=std::complex<double>(NievesQELCCPXSec::*)(double,double,double,double)const;friend type private_member(DeltaTag);};
template struct PrivateMember<DeltaTag,&NievesQELCCPXSec::deltaLindhard>;
struct PolarizationTag{using type=void(NievesQELCCPXSec::*)(TLorentzVector,double,double,bool,bool,int,int,int,int,bool,double&,double&,double&,double&,double&,double&,bool)const;friend type private_member(PolarizationTag);};
template struct PrivateMember<PolarizationTag,&NievesQELCCPXSec::CNCTCLimUcalc>;
void complex_value(std::ostream&out,std::complex<double>z){if(!std::isfinite(z.real())||!std::isfinite(z.imag()))throw std::runtime_error("Nonfinite native complex value");out<<'['<<z.real()<<','<<z.imag()<<']';}
int main(int argc,char**argv)try{
 if(argc!=3)throw std::runtime_error("nuclear_nieves_rpa INPUT NEW_OUTPUT");
 if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const auto*model=dynamic_cast<const NievesQELCCPXSec*>(AlgFactory::Instance()->GetAlgorithm("genie::NievesQELCCPXSec","Dipole"));
 if(!model)throw std::runtime_error("Native Nieves unavailable");
 auto*nuclear=dynamic_cast<const NuclearModelI*>(model->SubAlg("IntegralNuclearModel"));if(!nuclear||nuclear->ModelType(Target())!=kNucmLocalFermiGas)throw std::runtime_error("Initial polarization observer requires actual empty-target LFG branch");
 const double hbarc=constants::kLightSpeed*constants::kPlankConstant/units::fermi;
 std::ifstream in(argv[1]);std::ofstream out(argv[2]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::NievesQELCCPXSec/Dipole\",\"lfg_empty_target\":true,\"hbarc\":"<<hbarc<<",\"pion_mass\":"<<constants::kPionMass<<",\"registry\":";registry(out,model->GetConfig());out<<",\"nuclear_registry\":";registry(out,nuclear->GetConfig());out<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";char kind;unsigned count=0;
 while(in>>kind){
  if(kind=='R'){
   double q,dq,kf,m;int sign;if(!(in>>q>>dq>>kf>>m>>sign)||!std::isfinite(q+dq+kf+m)||!(dq>std::abs(q)&&kf>0&&m>0)||(sign!=1&&sign!=-1))throw std::runtime_error("Invalid relativistic row");
   auto value=(model->*private_member(RelTag{}))(q,dq,kf,m,sign>0,{});
   out<<"{\"kind\":\"R\",\"q0\":"<<q<<",\"momentum\":"<<dq<<",\"kf\":"<<kf<<",\"mass\":"<<m<<",\"sign\":"<<sign<<",\"value\":";complex_value(out,value);out<<"}\n";
  }else if(kind=='D'){
   double q,dq,rho,kf;if(!(in>>q>>dq>>rho>>kf)||!std::isfinite(q+dq+rho+kf)||!(dq>0&&rho>=0&&kf>0))throw std::runtime_error("Invalid Delta row");
   auto value=(model->*private_member(DeltaTag{}))(q,dq,rho,kf);
   out<<"{\"kind\":\"D\",\"q0\":"<<q<<",\"momentum\":"<<dq<<",\"density\":"<<rho<<",\"kf\":"<<kf<<",\"value\":";complex_value(out,value);out<<"}\n";
  }else if(kind=='P'){
   int a,z,sign;double radius,q,dq,m;if(!(in>>a>>z>>sign>>radius>>q>>dq>>m)||a<4||z<1||z>=a||(sign!=1&&sign!=-1)||!std::isfinite(radius+q+dq+m)||radius<0||!(dq>std::abs(q)&&m>0))throw std::runtime_error("Invalid polarization row");
   int hit=sign>0?2112:2212,ion=1000000000+10000*z+10*a;double cn=1,ct=1,cl=1,im=0,t0=0,r00=0;
   (model->*private_member(PolarizationTag{}))(TLorentzVector(0,0,dq,q),m,radius,sign>0,true,ion,a,z,a-z,hit==2212,cn,ct,cl,im,t0,r00,false);
   const double density=utils::nuclear::Density(radius,a),rho=a*density,rho0=a*utils::nuclear::Density(0,a);
   const double first=std::pow(3*constants::kPi2*density*(hit==2212?z:a-z),1./3.)*hbarc,second=std::pow(3*constants::kPi2*density*(hit==2212?a-z:z),1./3.)*hbarc;
   if(!std::isfinite(cn+ct+cl+im+t0+r00))throw std::runtime_error("Nonfinite native polarization");
   out<<"{\"kind\":\"P\",\"a\":"<<a<<",\"z\":"<<z<<",\"sign\":"<<sign<<",\"radius\":"<<radius<<",\"q0\":"<<q<<",\"momentum\":"<<dq<<",\"mass\":"<<m<<",\"density\":"<<rho<<",\"central_density\":"<<rho0<<",\"kf_initial\":"<<first<<",\"kf_final\":"<<second<<",\"coefficients\":["<<cn<<','<<ct<<','<<cl<<"],\"imaginary\":"<<im<<",\"t0\":"<<t0<<",\"r00\":"<<r00<<"}\n";
  }else throw std::runtime_error("Unknown row");
  out.flush();if(++count%32==0)std::cout<<"Nieves RPA dependency rows "<<count<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"Nieves RPA dependencies complete "<<count<<std::endl;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
