// Isolated observation of linked native Nieves tensor/support dependencies.
// No native source/layout edits; explicit existing private member access only.
#include <cmath>
#include <complex>
#include <fstream>
#include <iostream>
#include <memory>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Interaction/Interaction.h"
#include "Physics/QuasiElastic/XSection/NievesQELCCPXSec.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
template<class Tag,typename Tag::type Member>struct PrivateMember{
 friend typename Tag::type private_member(Tag){return Member;}
};
struct FFTag{using type=QELFormFactors NievesQELCCPXSec::*;friend type private_member(FFTag);};
template struct PrivateMember<FFTag,&NievesQELCCPXSec::fFormFactors>;
struct TensorTag{using type=double(NievesQELCCPXSec::*)(const TLorentzVector,const TLorentzVector,const TLorentzVector,const TLorentzVector,double,bool,const Target&,bool)const;friend type private_member(TensorTag);};
template struct PrivateMember<TensorTag,&NievesQELCCPXSec::LmunuAnumu>;
struct ImaginaryTag{using type=std::complex<double>(NievesQELCCPXSec::*)(double,double,double,double,double,bool,double&,double&)const;friend type private_member(ImaginaryTag);};
template struct PrivateMember<ImaginaryTag,&NievesQELCCPXSec::relLindhardIm>;
void write_p4(std::ostream&out,const TLorentzVector&v){out<<'['<<v.E()<<','<<v.Px()<<','<<v.Py()<<','<<v.Pz()<<']';}
TLorentzVector read_vector(std::istream&in){double e,x,y,z;if(!(in>>e>>x>>y>>z))throw std::runtime_error("Incomplete vector");if(!std::isfinite(e+x+y+z))throw std::runtime_error("Invalid vector");return TLorentzVector(x,y,z,e);}
int main(int argc,char**argv)try{
 if(argc<3)throw std::runtime_error("nuclear_nieves_tensor INPUT NEW_OUTPUT [XML_KEY=DOUBLE ...]");
 if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCQE");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*tunable=AlgConfigPool::Instance()->CommonList("Param","Tunable");tunable->UnLock();tunable->InhibitItemLocks();
 for(int i=3;i<argc;++i){std::string arg=argv[i];auto eq=arg.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Malformed override");double v=std::stod(arg.substr(eq+1));if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");tunable->Set(arg.substr(0,eq),v);}
 tunable->RestoreItemLocks();tunable->Lock();
 auto*model=const_cast<NievesQELCCPXSec*>(dynamic_cast<const NievesQELCCPXSec*>(AlgFactory::Instance()->GetAlgorithm("genie::NievesQELCCPXSec","Dipole")));
 if(!model)throw std::runtime_error("Native Nieves model unavailable");
 if(model->GetConfig().GetBool("PrintDebugData"))throw std::runtime_error("Debug average tensor profile unsupported");
 auto*ff=model->SubAlg("FormFactorsAlg");
 std::ifstream in(argv[1]);std::ofstream out(argv[2]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"genie::NievesQELCCPXSec/Dipole\",\"tensor_assume_free\":true,\"tensor_rpa_factors\":[1,1,1],\"registry\":";registry(out,model->GetConfig());
 out<<",\"ff_registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());
 out<<",\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";char kind;unsigned count=0;
 while(in>>kind){
  int sign;double q0,dq,mass;
  if(kind=='I'){
   double kn,kp;if(!(in>>sign>>q0>>dq>>kn>>kp>>mass)||!std::isfinite(q0+dq+kn+kp+mass)||!(dq>std::abs(q0)&&kn>=0&&kp>=0&&mass>0))throw std::runtime_error("Invalid imaginary row");
   if(sign!=1&&sign!=-1)throw std::runtime_error("Invalid sign");
   double t0,r00;const auto value=(model->*private_member(ImaginaryTag{}))(q0,dq,kn,kp,mass,sign>0,t0,r00);
   out<<"{\"kind\":\"I\",\"sign\":"<<sign<<",\"q0\":"<<q0<<",\"momentum\":"<<dq<<",\"kf_n\":"<<kn<<",\"kf_p\":"<<kp<<",\"mass\":"<<mass<<",\"imaginary\":"<<value.imag()<<",\"t0\":"<<t0<<",\"r00\":"<<r00<<"}\n";
  }else if(kind=='T'){
   if(!(in>>sign)||(sign!=1&&sign!=-1))throw std::runtime_error("Invalid sign");
   auto k=read_vector(in),p=read_vector(in),l=read_vector(in);
   if(!(in>>q0>>dq>>mass)||!std::isfinite(q0+dq+mass)||!(dq>std::abs(q0)&&mass>0&&k.E()>0))throw std::runtime_error("Invalid tensor row");
   std::unique_ptr<Interaction>s(Interaction::QELCC(1000060120,sign>0?2112:2212,sign>0?14:-14,k.E()));
   const double q2=dq*dq-q0*q0;s->KinePtr()->SetQ2(q2);auto&forms=model->*private_member(FFTag{});forms.Calculate(s.get());
   const double value=(model->*private_member(TensorTag{}))(k,p,l,TLorentzVector(0,0,dq,q0),mass,sign>0,s->InitState().Tgt(),true);
   if(!std::isfinite(value))throw std::runtime_error("Nonfinite tensor");
   out<<"{\"kind\":\"T\",\"sign\":"<<sign<<",\"neutrino\":";write_p4(out,k);out<<",\"initial_on_shell\":";write_p4(out,p);out<<",\"lepton\":";write_p4(out,l);
   out<<",\"q0\":"<<q0<<",\"momentum\":"<<dq<<",\"mass\":"<<mass<<",\"initial_ff_mass\":"<<s->InitState().Tgt().HitNucMass()<<",\"form_factors\":["<<forms.F1V()<<','<<forms.xiF2V()<<','<<forms.FA()<<','<<forms.Fp()<<"],\"value\":"<<value<<"}\n";
  }else throw std::runtime_error("Unknown row kind");
  out.flush();if(++count%32==0)std::cout<<"Nieves tensor/support rows "<<count<<std::endl;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"Nieves dependency rows "<<count<<std::endl;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
