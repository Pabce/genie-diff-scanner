// Native fixed-state Ahrens/RQEFG and empirical NC closure; GENIE is read-only.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/NuclearState/NuclearUtils.h"
#include "Physics/NuclearState/NuclearModelI.h"
#include "Physics/NuclearState/FermiMomentumTablePool.h"
#include "Physics/NuclearState/FermiMomentumTable.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
void number(std::ostream&out,double v){if(std::isfinite(v))out<<v;else out<<"null";}
int main(int argc,char**argv)try{
 if(argc<4||std::ifstream(argv[3]).good())throw std::runtime_error("nuclear_qel_suppression RQEFG|AhrensNC|EmpiricalNC INPUT NEW_OUTPUT [consumer::KEY=VALUE]");
 std::string requested=argv[1];if(requested!="RQEFG"&&requested!="AhrensNC"&&requested!="EmpiricalNC")throw std::runtime_error("Unknown model profile");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("MEC");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*pool=AlgConfigPool::Instance();
 const std::set<std::string> ahrens_keys={"WeinbergAngle","EL-Axial-Eta","QEL-FA0","QEL-Ma","QEL-Mv","AnomMagnMoment-P","AnomMagnMoment-N"};
 const std::set<std::string> empirical_keys={"EmpiricalMEC-APower","EmpiricalMEC-FracNCQE","EmpiricalMEC-FracPN_NC"};
 for(int i=4;i<argc;++i){std::string s=argv[i];auto c=s.find("::"),eq=s.rfind('=');if(c==std::string::npos||eq==std::string::npos||c>=eq)throw std::runtime_error("Bad override");
  auto consumer=s.substr(0,c),key=s.substr(c+2,eq-c-2),v=s.substr(eq+1);Registry*r=nullptr;
  if(consumer=="ahrens"&&ahrens_keys.count(key))r=pool->FindRegistry("genie::AhrensNCELPXSec","Default");
  else if(consumer=="empirical"&&empirical_keys.count(key))r=pool->FindRegistry("genie::EmpiricalMECPXSec2015","Default");
  else if(consumer=="integrator"&&(key=="gsl-relative-tolerance"||key=="gsl-max-size-of-subintervals"||key=="gsl-rule"))r=pool->FindRegistry("genie::QELXSec","Default");
  else throw std::runtime_error("Unsupported consumer/key");
  double value=std::stod(v);if(!std::isfinite(value))throw std::runtime_error("Nonfinite override");r->UnLock();r->InhibitItemLocks();
  if(consumer=="integrator"&&key!="gsl-relative-tolerance")r->Set(key,std::stoi(v));else r->Set(key,value);
  r->RestoreItemLocks();r->Lock();
 }
 auto*factory=AlgFactory::Instance();auto*nuclear_id=pool->GlobalParameterList();auto spec=nuclear_id->GetAlg("NuclearModel");
 auto*nuclear=dynamic_cast<const NuclearModelI*>(factory->GetAlgorithm(spec.name,spec.config));if(!nuclear)throw std::runtime_error("Missing selected nuclear model");
 const bool local=nuclear->ModelType(Target())==kNucmLocalFermiGas;
 auto*empirical=requested=="EmpiricalNC"?factory->GetAlgorithm("genie::EmpiricalMECPXSec2015","Default"):nullptr;
 if(empirical&&empirical->GetConfig().Exists("IntegrateForReweighting")&&empirical->GetConfig().GetBool("IntegrateForReweighting"))throw std::runtime_error("Normal empirical NC profile rejects IntegrateForReweighting=true");
 auto*ahrens=empirical?empirical->SubAlg("XSecModel-QEL-NC"):factory->GetAlgorithm("genie::AhrensNCELPXSec","Default");
 if(ahrens->Id().Name()!="genie::AhrensNCELPXSec")throw std::runtime_error("Selected NC child is not Ahrens");
 if(ahrens->SubAlg("XSec-Integrator")->Id().Name()!="genie::QELXSec")throw std::runtime_error("Selected Ahrens integrator is not QELXSec");
 auto*qe=dynamic_cast<const XSecAlgorithmI*>(ahrens);auto*mec=dynamic_cast<const XSecAlgorithmI*>(empirical);
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O failure");out<<std::setprecision(17);
 out<<"{\"profile\":"<<quote(requested)<<",\"ahrens_registry\":";registry(out,ahrens->GetConfig());out<<",\"integrator_registry\":";registry(out,ahrens->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"empirical_registry\":";if(empirical)registry(out,empirical->GetConfig());else out<<"null";
 out<<",\"nuclear_algorithm\":"<<quote(spec.name)<<",\"nuclear_config\":"<<quote(spec.config)<<",\"empty_target_model_type\":"<<int(nuclear->ModelType(Target()))<<",\"uses_local_density\":"<<(local?"true":"false")<<",\"nuclear_registry\":";registry(out,nuclear->GetConfig());
 const double hbarc=constants::kLightSpeed*constants::kPlankConstant/units::fermi;
 out<<",\"hbarc\":"<<hbarc<<",\"pmax\":0.5,\"resolved_xml\":{";bool first=true;
 for(auto n:{"CommonParam.xml","AhrensNCELPXSec.xml","QELXSec.xml","LocalFGM.xml","NuclearModelMap.xml","FermiMomentumTables.xml","EmpiricalMECPXSec2015.xml","MECXSec.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(utils::xml::GetXMLFilePath(n));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";size_t count=0;
 if(requested=="RQEFG"){
  double q2,mass,kfi,kff,pmax;
  while(in>>q2>>mass>>kfi>>kff>>pmax){double value=utils::nuclear::RQEFG_generic(-q2,mass,kfi,kff,pmax);out<<"{\"value\":";number(out,value);out<<",\"finite\":"<<(std::isfinite(value)?"true":"false")<<"}\n";++count;}
 }else{
  int target,hit,probe,total;double energy,q2,radius;
  while(in>>target>>hit>>probe>>energy>>q2>>radius>>total){
   if(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)throw std::runtime_error("NC neutrino probe required");
   if(requested=="EmpiricalNC"){
    if(radius!=0||total!=1)throw std::runtime_error("Empirical NC is a normal total with newly constructed QE child states at radius zero");
    std::unique_ptr<Interaction>state(Interaction::MECNC(target,hit,probe,energy));
    std::unique_ptr<Interaction>p(Interaction::QELNC(target,kPdgProton,probe,energy)),n(Interaction::QELNC(target,kPdgNeutron,probe,energy));
    double value=mec->Integral(state.get()),xp=qe->Integral(p.get()),xn=qe->Integral(n.get());
    out<<"{\"value\":";number(out,value);out<<",\"proton_total\":";number(out,xp);out<<",\"neutron_total\":";number(out,xn);out<<",\"proton_radius\":"<<p->InitState().Tgt().HitNucPosition()<<",\"neutron_radius\":"<<n->InitState().Tgt().HitNucPosition()<<"}\n";
   }else{
    if(hit!=kPdgProton&&hit!=kPdgNeutron)throw std::runtime_error("Ahrens needs proton/neutron hit");
    std::unique_ptr<Interaction>state(Interaction::QELNC(target,hit,probe,energy));state->InitStatePtr()->TgtPtr()->SetHitNucPosition(radius);state->KinePtr()->SetQ2(q2);
    const auto&t=state->InitState().Tgt();double kf=0;
    if(t.IsNucleus()&&t.A()!=2){if(local){double n=hit==kPdgProton?t.Z():t.N();kf=std::pow(3*constants::kPi2*n*utils::nuclear::Density(radius,t.A()),1./3.)*hbarc;}else kf=FermiMomentumTablePool::Instance()->GetTable("Default")->FindClosestKF(target,hit);}
    double value=total?qe->Integral(state.get()):qe->XSec(state.get(),kPSQ2fE);
    double suppression=utils::nuclear::NuclQELXSecSuppression("Default",.5,state.get());
    Interaction free(*state);free.SetBit(kIAssumeFreeNucleon);double free_value=qe->XSec(&free,kPSQ2fE);
    auto limits=state->PhaseSpace().Limits(kKVQ2);
    out<<"{\"value\":";number(out,value);out<<",\"suppression\":";number(out,suppression);out<<",\"free_value\":";number(out,free_value);out<<",\"kf\":"<<kf<<",\"radius\":"<<radius<<",\"hit_mass\":"<<t.HitNucMass()<<",\"hit_p4_mass\":"<<t.HitNucP4().M()<<",\"species_count\":"<<(hit==kPdgProton?t.Z():t.N())<<",\"q2_lower\":"<<limits.min<<",\"q2_upper\":"<<limits.max<<"}\n";
   }
   if(++count%100==0){out.flush();std::cout<<"Nuclear NC oracle progress "<<count<<" rows\n"<<std::flush;}
  }
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");std::cout<<"Nuclear NC oracle complete "<<count<<" rows\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
