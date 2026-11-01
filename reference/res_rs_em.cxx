// Literal named free Rein-Sehgal EM observer; linked GENIE remains read-only.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/BaryonResUtils.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Physics/Resonance/XSection/RSHelicityAmplModelI.h"
#define private public
#include "Physics/Resonance/XSection/ReinSehgalRESPXSec.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc<4||std::string(argv[1])!="EM-NoPauliBlock")throw std::runtime_error("res_rs_em EM-NoPauliBlock INPUT NEW_OUTPUT [KEY=VALUE]");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Ambient native override");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11m_00_000");run->SetEventGeneratorList("EM");run->EnableBareXSecPreCalc(false);run->BuildTune();
 const std::set<std::string>keys={"RES-CC-XSecScale","RES-NC-XSecScale","RES-EM-XSecScale","RES-Zeta","RES-Omega","RES-Ma","RES-Mv","WeinbergAngle","CKM-Vud","Wcut","MaxNWidthForN0Res","MaxNWidthForGNRes","MaxNWidthForN2Res"};
 auto*r=AlgConfigPool::Instance()->FindRegistry("genie::ReinSehgalRESPXSec","EM-NoPauliBlock");if(!r)throw std::runtime_error("Missing named registry");r->UnLock();r->InhibitItemLocks();
 for(int i=4;i<argc;++i){std::string s=argv[i];auto eq=s.rfind('=');if(eq==std::string::npos)throw std::runtime_error("Malformed override");auto key=s.substr(0,eq);double value=std::stod(s.substr(eq+1));if(!keys.count(key)||!std::isfinite(value))throw std::runtime_error("Unknown/nonfinite control");r->Set(key,value);}r->RestoreItemLocks();r->Lock();
 const auto*model=dynamic_cast<const ReinSehgalRESPXSec*>(AlgFactory::Instance()->GetAlgorithm("genie::ReinSehgalRESPXSec","EM-NoPauliBlock"));
 if(!model||!model->fNormBW||!model->fWghtBW||!model->fUsingDisResJoin)throw std::runtime_error("Outside initial normalized weighted joining profile");
 for(auto pair:{std::make_pair(model->fHAmplModelEMp,"genie::RSHelicityAmplModelEMp"),std::make_pair(model->fHAmplModelEMn,"genie::RSHelicityAmplModelEMn")})if(!pair.first||pair.first->Id().Name()!=pair.second||pair.first->Id().Config()!="Default")throw std::runtime_error("Actual EM helicity provider mismatch");
 const char*names[]={"P33(1232)","S11(1535)","D13(1520)","S11(1650)","D13(1700)","D15(1675)","S31(1620)","D33(1700)","P11(1440)","P33(1600)","P13(1720)","F15(1680)","P31(1910)","P33(1920)","F35(1905)","F37(1950)","P11(1710)","F17(1970)"};
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"tune\":\"G21_11m_00_000\",\"algorithm\":"<<quote(model->Id().Name())<<",\"profile\":"<<quote(model->Id().Config())<<",\"registry\":";registry(out,model->GetConfig());out<<",\"integrator_registry\":";registry(out,model->SubAlg("XSec-Integrator")->GetConfig());
 out<<",\"proton_provider\":"<<quote(model->fHAmplModelEMp->Id().Key())<<",\"neutron_provider\":"<<quote(model->fHAmplModelEMn->Id().Key())<<",\"parameters\":{";
 bool first=true;for(const auto&key:keys){if(!first)out<<',';first=false;double value=0.;
  if(key=="MaxNWidthForN0Res")value=model->fN0ResMaxNWidths;else if(key=="MaxNWidthForGNRes")value=model->fGnResMaxNWidths;else if(key=="MaxNWidthForN2Res")value=model->fN2ResMaxNWidths;else value=model->GetConfig().GetDouble(key);out<<quote(key)<<':'<<value;
 }
 out<<"},\"options\":{\"weight_bw\":true,\"normalize_bw\":true,\"use_join\":true},\"actual\":{\"ma2\":"<<model->fMa2<<",\"mv2\":"<<model->fMv2<<",\"zeta\":"<<model->fZeta<<",\"omega\":"<<model->fOmega<<",\"scale_em\":"<<model->fXSecScaleEM<<",\"scale_cc\":"<<model->fXSecScaleCC<<",\"scale_nc\":"<<model->fXSecScaleNC<<",\"vud2\":"<<model->fVud2<<",\"sin4w\":"<<model->fSin48w<<",\"wcut\":"<<model->fWcut<<"},\"resonances\":[";
 for(int i=0;i<18;++i){if(i)out<<',';const auto res=utils::res::FromString(names[i]);out<<"{\"name\":"<<quote(names[i])<<",\"mass\":"<<utils::res::Mass(res)<<",\"width\":"<<utils::res::Width(res)<<",\"norm\":"<<utils::res::BWNorm(res,model->fN0ResMaxNWidths,model->fN2ResMaxNWidths,model->fGnResMaxNWidths)<<'}';}
 out<<"],\"constants\":{\"alpha\":"<<constants::kAem<<",\"proton_mass\":"<<constants::kProtonMass<<",\"neutron_mass\":"<<constants::kNeutronMass<<",\"neutral_pion_mass\":"<<constants::kPi0Mass<<",\"photon_test\":"<<constants::kPhotontest<<",\"small_number\":"<<controls::kASmallNum<<",\"q2_min\":"<<KPhaseSpace::GetQ2MinEM()<<"},\"resolved_xml\":{";
 first=true;for(auto name:{"CommonParam.xml","ReinSehgalRESPXSec.xml","ReinSehgalRESXSecFast.xml","RSHelicityAmplModelEMp.xml","RSHelicityAmplModelEMn.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int index,hit,probe;double e,w,q;unsigned count=0;
 while(in>>index>>hit>>probe>>e>>w>>q){
  if(index<0||index>=18||(hit!=2212&&hit!=2112)||(abs(probe)!=11&&abs(probe)!=13&&abs(probe)!=15)||!std::isfinite(e+w+q)||e<=0||w<=0||q<0)throw std::runtime_error("Invalid row");
  std::unique_ptr<Interaction>state(Interaction::RESEM(hit==2212?1000010010:1000000010,hit,probe,e));state->SetBit(kIAssumeFreeNucleon);state->ExclTagPtr()->SetResonance(utils::res::FromString(names[index]));state->KinePtr()->SetW(w);state->KinePtr()->SetQ2(q);
  const double value=model->XSec(state.get(),kPSWQ2fE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native density");const auto wl=state->PhaseSpace().WLim(),ql=state->PhaseSpace().Q2Lim_W();const auto&t=state->InitState().Tgt();
  out<<"{\"resonance\":"<<index<<",\"hit\":"<<hit<<",\"probe\":"<<probe<<",\"energy\":"<<e<<",\"w\":"<<w<<",\"q2\":"<<q<<",\"value\":"<<value<<",\"mass\":"<<t.HitNucMass()<<",\"lepton_mass\":"<<state->FSPrimLepton()->Mass()<<",\"actual_a\":"<<t.A()<<",\"actual_z\":"<<t.Z()<<",\"assume_free\":true,\"valid_process\":"<<(model->ValidProcess(state.get())?"true":"false")<<",\"valid_kinematics\":"<<(model->ValidKinematics(state.get())?"true":"false")<<",\"w_limits\":["<<wl.min<<','<<wl.max<<"],\"q2_limits\":["<<ql.min<<','<<ql.max<<"]}\n";
  if(++count%100==0){out.flush();std::cout<<"RS EM native rows "<<count<<std::endl;}
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");std::cout<<"RS EM native complete "<<count<<std::endl;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
