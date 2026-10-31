// Development-only direct free weak RS density/integral oracle.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="RS")throw std::runtime_error("usage: res_weak_xsec RS INPUT OUTPUT [KEY=VALUE ...]");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::set<std::string> allowed={"RES-Zeta","RES-Omega","RES-Ma","RES-Mv","Wcut","MaxNWidthForN0Res","MaxNWidthForN2Res","MaxNWidthForGNRes","RES-CC-XSecScale","RES-NC-XSecScale","CKM-Vud","WeinbergAngle","gsl-relative-tolerance","gsl-max-eval"};
 auto*reg=AlgConfigPool::Instance()->CommonList("Param","Tunable");reg->UnLock();reg->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');std::string key=s.substr(0,eq);if(!allowed.count(key))throw std::runtime_error("Unknown override");if(key=="gsl-max-eval")reg->Set(key,std::stoi(s.substr(eq+1)));else reg->Set(key,std::stod(s.substr(eq+1)));}reg->RestoreItemLocks();reg->Lock();
 const auto*model=AlgFactory::Instance()->GetAlgorithm("genie::ReinSehgalRESPXSec","NoPauliBlock");const auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);
 const char* names[]={"P33(1232)","S11(1535)","D13(1520)","S11(1650)","D13(1700)","D15(1675)","S31(1620)","D33(1700)","P11(1440)","P33(1600)","P13(1720)","F15(1680)","P31(1910)","P33(1920)","F35(1905)","F37(1950)","P11(1710)","F17(1970)"};
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(model->Id().Name())<<",\"config\":"<<quote(model->Id().Config())<<",\"registry\":";registry(out,model->GetConfig());out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"resonances\":[";
 const auto&r=model->GetConfig();const double n0=r.Exists("MaxNWidthForN0Res")?r.GetDouble("MaxNWidthForN0Res"):6.,n2=r.Exists("MaxNWidthForN2Res")?r.GetDouble("MaxNWidthForN2Res"):2.,ng=r.Exists("MaxNWidthForGNRes")?r.GetDouble("MaxNWidthForGNRes"):4.;
 for(int i=0;i<18;++i){if(i)out<<',';auto res=utils::res::FromString(names[i]);out<<"{\"name\":"<<quote(names[i])<<",\"mass\":"<<utils::res::Mass(res)<<",\"width\":"<<utils::res::Width(res)<<",\"norm\":"<<utils::res::BWNorm(res,n0,n2,ng)<<'}';}
 out<<"],\"pdg_masses\":{";bool first=true;for(int pdg:{11,13,15,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"constants\":{\"fermi_constant\":"<<constants::kGF<<",\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"photon_test\":"<<constants::kPhotontest<<"},\"resolved_xml\":{";
 first=true;for(auto name:{"CommonParam.xml","ReinSehgalRESPXSec.xml","ReinSehgalRESXSecFast.xml","RSHelicityAmplModelCC.xml","RSHelicityAmplModelNCp.xml","RSHelicityAmplModelNCn.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int res,current,hit,probe,total;double energy,w,q2;size_t count=0;
 while(in>>res>>current>>hit>>probe>>energy>>w>>q2>>total){
  if(res<0||res>17||current<0||current>1||!std::isfinite(energy)||energy<=0||!std::isfinite(w)||w<=0||!std::isfinite(q2)||q2<0)throw std::runtime_error("Invalid row");
  const int target=hit==2212?1000010010:1000000010;
  std::unique_ptr<Interaction> state(current?Interaction::RESNC(target,hit,probe,energy):Interaction::RESCC(target,hit,probe,energy));state->SetBit(kIAssumeFreeNucleon);state->ExclTagPtr()->SetResonance(utils::res::FromString(names[res]));state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q2);
  double value=total?xs->Integral(state.get()):xs->XSec(state.get(),kPSWQ2fE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native value");
  const auto wl=state->PhaseSpace().WLim(),ql=state->PhaseSpace().Q2Lim_W();
  out<<"{\"value\":"<<value<<",\"valid_process\":"<<(xs->ValidProcess(state.get())?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(state.get())?"true":"false")<<",\"W_bounds\":["<<wl.min<<','<<wl.max<<"],\"Q2_bounds\":["<<ql.min<<','<<ql.max<<"],\"threshold\":"<<state->PhaseSpace().Threshold()<<"}\n";
  if(++count%1000==0){out.flush();std::cout<<"Native weak RS progress "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"Native weak RS complete "<<count<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
