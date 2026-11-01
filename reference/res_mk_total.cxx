// Development-only MK2020 native total/normalized-cube oracle; angular adapter remains sealed.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include <Math/IntegratorMultiDim.h>
#include <Math/AdaptiveIntegratorMultiDim.h>
#include "Physics/Resonance/XSection/SPPXSecWithCache.h"
#include "Framework/Numerical/GSLUtils.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/Interaction/SppChannel.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4)throw std::runtime_error("usage: res_mk_total NoPauliBlock|Default INPUT OUTPUT [KEY=VALUE ...]");
 std::string profile=argv[1];if(profile!="Default"&&profile!="NoPauliBlock")throw std::runtime_error("Unknown profile");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient override");
 unsetenv("GXMLPATH");auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("CCRES");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::set<std::string> allowed={"RES-Omega","RES-Ma","RES-Mv","RES-CA50","RES-CC-XSecScale","RES-NC-XSecScale","CKM-Vud","WeinbergAngle","GVCAL-Cv3","GVCAL-Cv4","GVCAL-Cv51","GVCAL-Cv52","FermiConstant","MK-fPi","QEL-FA0","QEL-Ma","MK-Frho0","MK-NonResBkg-VWmin","MK-NonResBkg-VWmax","MK-NonResBkg-V0","MK-NonResBkg-V1","MK-NonResBkg-V2","MK-NonResBkg-V3","Mass-rho770","MK-WMax","AnomMagnMoment-P","AnomMagnMoment-N","EL-Mv","Galster-Gen-p","Wcut","gsl-relative-tolerance"};
 auto*reg=AlgConfigPool::Instance()->CommonList("Param","Tunable");reg->UnLock();reg->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.find('=');auto key=s.substr(0,eq);if(key=="ResonanceNameList")reg->Set(key,s.substr(eq+1));else if(key=="gsl-integration-type")reg->Set(key,s.substr(eq+1));else if(key=="gsl-max-eval"||key=="gsl-min-eval")reg->Set(key,std::stoi(s.substr(eq+1)));else if(key=="UseAuthorCode")reg->Set(key,std::stoi(s.substr(eq+1))!=0);else if(allowed.count(key))reg->Set(key,std::stod(s.substr(eq+1)));else throw std::runtime_error("Unknown override");}reg->RestoreItemLocks();reg->Lock();
 const auto*model=AlgFactory::Instance()->GetAlgorithm("genie::MKSPPPXSec2020",profile);const auto*xs=dynamic_cast<const XSecAlgorithmI*>(model);
 const char*names[]={"P33(1232)","S11(1535)","D13(1520)","S11(1650)","D13(1700)","D15(1675)","S31(1620)","D33(1700)","P11(1440)","P33(1600)","P13(1720)","F15(1680)","P31(1910)","P33(1920)","F35(1905)","F37(1950)","P11(1710)","F17(1970)"};
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"profile\":"<<quote(profile)<<",\"registry\":";registry(out,model->GetConfig());out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"providers\":{";bool first=true;for(auto name:{"CCFormFactorsAlg","EMFormFactorsAlg"}){if(!first)out<<',';first=false;auto*ff=model->SubAlg(name);out<<quote(name)<<":{\"registry\":";registry(out,ff->GetConfig());out<<",\"elastic_registry\":";registry(out,ff->SubAlg("ElasticFormFactorsModel")->GetConfig());if(std::string(name)=="CCFormFactorsAlg"){out<<",\"axial_registry\":";registry(out,ff->SubAlg("AxialFormFactorModel")->GetConfig());}out<<'}';}
 out<<"},\"resonances\":[";for(int r=0;r<18;++r){if(r)out<<',';auto res=utils::res::FromString(names[r]);out<<"{\"name\":"<<quote(names[r])<<",\"mass\":"<<utils::res::Mass(res)<<",\"width\":"<<utils::res::Width(res)<<",\"branching\":"<<SppChannel::BranchingRatio(res)<<",\"angular_momentum\":"<<utils::res::AngularMom(res)<<",\"cj\":"<<utils::res::Cjsgn_plus(res)<<",\"ds\":"<<utils::res::Dsgn(res)<<'}';}
 out<<"],\"masses\":{";first=true;for(int pdg:{11,13,15,111,211,-211,2212,2112}){if(!first)out<<',';first=false;out<<quote(std::to_string(pdg))<<':'<<PDGLibrary::Instance()->Find(pdg)->Mass();}
 out<<"},\"resolved_xml\":{";first=true;for(auto name:{"CommonParam.xml","MKSPPPXSec2020.xml","SPPXSec.xml","MKFFCC.xml","MKFFEM.xml","GalsterELFormFactorsModel.xml","DipoleAxialFormFactorModel.xml","RSHelicityAmplModelCC.xml","RSHelicityAmplModelNCp.xml","RSHelicityAmplModelNCn.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int channel,probe,dimension;double energy,w,q2,ctp,phi;size_t count=0;
 while(in>>channel>>probe>>energy>>w>>q2>>ctp>>phi>>dimension){
  if(channel<1||channel>14||dimension<0||dimension>5)throw std::runtime_error("Invalid row");
  auto ch=static_cast<SppChannel_t>(channel);bool cc=channel<=3||(channel>=8&&channel<=10);int hit=SppChannel::InitStateNucleon(ch),nuc=SppChannel::FinStateNucleon(ch),pion=SppChannel::FinStatePion(ch);
  std::unique_ptr<Interaction> state(cc?Interaction::RESCC(hit==2212?1000010010:1000000010,hit,probe,energy):Interaction::RESNC(hit==2212?1000010010:1000000010,hit,probe,energy));
  state->ProcInfoPtr()->Set(kScSinglePion,cc?kIntWeakCC:kIntWeakNC);state->SetBit(kIAssumeFreeNucleon);state->ExclTagPtr()->SetNNucleons(nuc==2212,nuc==2112);state->ExclTagPtr()->SetNPions(pion==211,pion==111,pion==-211);state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q2);state->KinePtr()->SetKV(kKVctp,ctp);state->KinePtr()->SetKV(kKVphip,phi);
  double value=0,error=-1;int status=-1,evaluations=-1;const auto&ir=model->SubAlg("XSec-Integrator")->GetConfig();
  double wcut=ir.Exists("Wcut")?ir.GetDouble("Wcut"):-1.;int maxeval=ir.Exists("gsl-max-eval")?ir.GetInt("gsl-max-eval"):1000000;
  if(dimension==0||dimension==5){
   genie::utils::gsl::d3XSecMK_dWQ2CosTheta_E func(xs,state.get(),wcut);const double unit=1E-38*genie::units::cm2;
   if(dimension==5){double x[3]={w,q2,ctp};value=func(x)*unit;}
   else if(energy<state->PhaseSpace().Threshold_SPP_iso()){value=0;error=0;status=0;evaluations=0;}
   else{
    double tolerance=ir.Exists("gsl-relative-tolerance")?ir.GetDouble("gsl-relative-tolerance"):1e-5;int mineval=ir.Exists("gsl-min-eval")?ir.GetInt("gsl-min-eval"):7500;
    auto type=genie::utils::gsl::IntegrationNDimTypeFromString(ir.Exists("gsl-integration-type")?ir.GetString("gsl-integration-type"):"adaptive");
    ROOT::Math::IntegratorMultiDim ig(type,0,tolerance,maxeval);if(type==ROOT::Math::IntegrationMultiDim::kADAPTIVE)dynamic_cast<ROOT::Math::AdaptiveIntegratorMultiDim*>(ig.GetIntegrator())->SetMinPts(mineval);
    ig.SetFunction(func);double lo[3]={0,0,0},hi[3]={1,1,1};value=ig.Integral(lo,hi)*unit;error=ig.Error()*unit;status=ig.Status();evaluations=ig.GetIntegrator()->NEval();
   }
  }else if(dimension==1)value=xs->Integral(state.get());
  else value=xs->XSec(state.get(),dimension==4?kPSWQ2ctpphipfE:dimension==3?kPSWQ2ctpfE:kPSWQ2fE);
  auto wl=state->PhaseSpace().WLim_SPP_iso(),ql=state->PhaseSpace().Q2Lim_W_SPP_iso();
  out<<"{\"value\":";if(std::isfinite(value))out<<value;else out<<"null";out<<",\"integration_error\":";if(error>=0&&std::isfinite(error))out<<error;else out<<"null";out<<",\"integration_status\":"<<status<<",\"evaluations\":"<<evaluations<<",\"evaluation_cap\":"<<maxeval<<",\"valid_process\":"<<(xs->ValidProcess(state.get())?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(state.get())?"true":"false")<<",\"w_limits\":["<<wl.min<<','<<wl.max<<"],\"q2_limits\":["<<ql.min<<','<<ql.max<<"]}\n";
  if(++count%1000==0){out.flush();std::cout<<"MK2020 progress "<<count<<'\n'<<std::flush;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete rows");std::cout<<"MK2020 complete "<<count<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
