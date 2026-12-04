// Development-only optional APFEL reference profile. Never writes to GENIE.
// Native HEDIS sources are included unchanged under distinct class symbols.
#define __GENIE_APFEL_ENABLED__
#define HEDISPXSec HEDISPXSecAPFEL
#define HEDISStrucFunc HEDISStrucFuncAPFEL
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <locale>
#include <set>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/HEDIS/XSection/HEDISPXSec.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
namespace fs=std::filesystem;
struct SettingsAccess {using type=SF_info HEDISPXSec::*; friend type member(SettingsAccess);};
struct ResolvedAccess {using type=SF_info HEDISStrucFunc::*; friend type member(ResolvedAccess);};
struct XAccess {using type=std::vector<double> HEDISStrucFunc::*; friend type member(XAccess);};
struct QAccess {using type=std::vector<double> HEDISStrucFunc::*; friend type member(QAccess);};
template<typename Tag, typename Tag::type Value> struct Access {friend typename Tag::type member(Tag){return Value;}};
template struct Access<SettingsAccess,&HEDISPXSec::fSFinfo>;
template struct Access<ResolvedAccess,&HEDISStrucFunc::fSF>;
template struct Access<XAccess,&HEDISStrucFunc::sf_x_array>;
template struct Access<QAccess,&HEDISStrucFunc::sf_q2_array>;
// Development-only observer policy: retain the native computed SF values at
// full double precision when the unmodified GENIE constructor writes its table.
// This is a separate pre-serialization mathematical profile, not native_text6.
struct FullDoublePrecision : std::num_put<char> {
 iter_type do_put(iter_type out,std::ios_base& stream,char fill,double value) const override {
  auto previous=stream.precision(17);
  auto result=std::num_put<char>::do_put(out,stream,fill,value);
  stream.precision(previous);return result;
 }
};
int main(int argc,char**argv)try {
 std::locale::global(std::locale(std::locale::classic(),new FullDoublePrecision));
 if(argc<4)throw std::runtime_error("usage: hedis_apfel TUNE INPUT OUTPUT [KEY=VALUE]");
 std::string tune=argv[1];
 if(std::set<std::string>{"GHE19_00a_00_000","GHE19_00b_00_000","GHE19_00c_00_000","GHE19_00d_00_000"}.count(tune)!=1)throw std::runtime_error("Explicit GHE19 profile required");
 fs::path output=fs::weakly_canonical(argv[3]);
 const fs::path root="/Users/pbarham/opt/diff-xsec";
 auto relative=output.lexically_relative(root/"audit");
 if(relative.empty()||relative.string().rfind("..",0)==0||fs::exists(output))throw std::runtime_error("Fresh output below genie-diff-scanner/audit required");
 // DirectCampaign attempt names include the content-addressed request key.
 auto attempt=output.parent_path().filename().string();
 auto sep=attempt.find("-attempt-");if(sep==std::string::npos)throw std::runtime_error("Content-addressed campaign request required");
 // Exact request identity includes runtime, source, XML and all overrides.
 // On retry native complete per-channel tables are resumed; incomplete files
 // are detected by the unmodified native constructor.
 auto tablebase=root/"out/hedis-apfel-cache"/attempt.substr(0,sep);
 fs::create_directories(tablebase);setenv("HEDIS_SF_DATA_PATH",tablebase.c_str(),1);
 auto*run=RunOpt::Instance();run->SetTuneName(tune);run->SetEventGeneratorList("HEDIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*reg=AlgConfigPool::Instance()->FindRegistry("genie::HEDISPXSec","Default");
 if(!reg)throw std::runtime_error("Missing HEDIS registry");
 const std::set<std::string> continuous={"Xsec-Wmin","XGrid-Min","Q2Grid-Min","Q2Grid-Max","MassW","MassZ","Rho","Sin2ThW","Mud","Mus","Mub","Mcd","Mcs","Mcb","Mtd","Mts","Mtb"};
 const std::set<std::string> integers={"NGridX","NGridQ2","Quark-Threshold"};
 reg->UnLock();reg->InhibitItemLocks();
 // Explicit bounded numerical profile. Never accidentally generate 400x400.
 reg->Set("NGridX",16);reg->Set("NGridQ2",16);
 for(int i=4;i<argc;++i){std::string arg=argv[i];auto eq=arg.find('=');if(eq==std::string::npos)throw std::runtime_error("Malformed override");
  auto key=arg.substr(0,eq),value=arg.substr(eq+1);
  if(continuous.count(key)){double v=std::stod(value);if(!std::isfinite(v))throw std::runtime_error("Nonfinite override");reg->Set(key,v);}
  else if(integers.count(key)){size_t end;int v=std::stoi(value,&end);if(end!=value.size())throw std::runtime_error("Integer required");reg->Set(key,v);}
  else if(key=="Mass-Terms"){if(value!="True"&&value!="False")throw std::runtime_error("Boolean required");reg->Set(key,value=="True");}
  else throw std::runtime_error("Unsupported override");
 }
 reg->RestoreItemLocks();reg->Lock();
 auto*configured=AlgFactory::Instance()->GetAlgorithm("genie::HEDISPXSec","Default");
 if(!configured)throw std::runtime_error("Missing ordinary configuration reference");
 auto*xs=new HEDISPXSec;xs->Configure(configured->GetConfig());auto*alg=xs;
 auto info=xs->*member(SettingsAccess{});
 if(info.LHAPDFmember!=0||std::set<std::string>{"cteq6","HERAPDF15NLO_EIG","NNPDF31sx_nlo_as_0118_LHCb_nf_6"}.count(info.LHAPDFset)!=1)throw std::runtime_error("Exact central PDF profile required");
 if(info.NGridX<2||info.NGridQ2<2||info.NGridX>64||info.NGridQ2>64||info.XGridMin<=0||info.XGridMin>=1||info.Q2GridMin<=0||info.Q2GridMax<=info.Q2GridMin||info.QrkThrs<0||info.QrkThrs>3)throw std::runtime_error("Invalid or oversized pilot grid");
 std::cout<<"HEDIS generating/loading bounded "<<info.NGridX<<'x'<<info.NGridQ2<<" SF grid at "<<tablebase<<'\n'<<std::flush;
 auto*sf=HEDISStrucFunc::Instance(info);
 std::ifstream input(argv[2]);std::ofstream out(output);if(!input||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());
 out<<",\"table_directory\":"<<quote((tablebase/run->Tune()->Name()).string())<<",\"derived_sin2_theta_w\":"<<(sf->*member(ResolvedAccess{})).Sin2ThW;
 auto axis=[&](const char*name,const std::vector<double>&v){out<<",\""<<name<<"\":[";for(size_t i=0;i<v.size();++i){if(i)out<<',';out<<v[i];}out<<']';};
 axis("x_knots",sf->*member(XAccess{}));axis("q2_knots",sf->*member(QAccess{}));
 out<<",\"gf\":"<<constants::kGF<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","HEDISPXSec.xml","HEDISXSec.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"],\"adapter_profile\":\"optional_APFEL311_named_native_classes;ordinary_resolved_registry;explicit16x16_default_grid;observer_full_precision_SF_serialization;checkpoint_per_channel;no_events\"}\n";
 int target,hit,probe,current,iq,sea,fq,assume;double energy,x,q2;size_t count=0;
 while(input>>target>>hit>>probe>>current>>energy>>x>>q2>>iq>>sea>>fq>>assume){
  if(current!=1&&current!=2)throw std::runtime_error("CC or NC required");
  std::unique_ptr<Interaction> state(current==1?Interaction::DISCC(target,hit,probe,energy):Interaction::DISNC(target,hit,probe,energy));
  auto*tgt=state->InitStatePtr()->TgtPtr();tgt->SetHitQrkPdg(iq);tgt->SetHitSeaQrk(sea!=0);state->ExclTagPtr()->SetFinalQuark(fq);
  if(assume)state->SetBit(kIAssumeFreeNucleon);
  double mass=tgt->HitNucMass(),y=q2/(2*mass*energy*x),w=std::sqrt(std::max(0.,mass*mass+q2*(1/x-1)));
  state->KinePtr()->Setx(x);state->KinePtr()->Sety(y);state->KinePtr()->SetQ2(q2);state->KinePtr()->SetW(w);
  SF_xQ2 values=sf->EvalQrkSFLO(state.get(),x,q2);
  double density=xs->XSec(state.get(),kPSxQ2fE),xy=xs->XSec(state.get(),kPSxyfE);
  if(!std::isfinite(density)||!std::isfinite(xy)||!std::isfinite(values.F1)||!std::isfinite(values.F2)||!std::isfinite(values.F3))throw std::runtime_error("Nonfinite HEDIS output");
  auto wl=state->PhaseSpace().WLim(),ql=state->PhaseSpace().Q2Lim_W();
  out<<"{\"value_xq2\":"<<density<<",\"value_xy\":"<<xy<<",\"sf\":["<<values.F1<<','<<values.F2<<','<<values.F3<<"],\"nucleon_mass\":"<<mass<<",\"lepton_mass\":"<<state->FSPrimLepton()->Mass()<<",\"y\":"<<y<<",\"w\":"<<w<<",\"target_z\":"<<tgt->Z()<<",\"target_n\":"<<tgt->N()<<",\"valid_process\":"<<(xs->ValidProcess(state.get())?"true":"false")<<",\"valid_kinematics\":"<<(xs->ValidKinematics(state.get())?"true":"false")<<",\"phase\":["<<wl.min<<','<<wl.max<<','<<ql.min<<','<<ql.max<<"]}\n";
  if(++count%100==0){out.flush();std::cout<<"HEDIS completed "<<count<<" points\n"<<std::flush;}
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete input/output");out.flush();std::cout<<"HEDIS complete "<<count<<'\n'<<std::flush;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n'<<std::flush;std::_Exit(2);}

// Compile the read-only pinned native implementations under the class aliases.
#include "Physics/HEDIS/XSection/HEDISStrucFunc.cxx"
#include "Physics/HEDIS/XSection/HEDISPXSec.cxx"
