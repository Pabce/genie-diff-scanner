// Native composition contract probe. Instrumented children isolate dispatcher
// behavior; this does not qualify any omitted physical child algorithm.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Physics/Common/NormXSec.h"
#include "Physics/Common/XSecLinearCombinations.h"
#include "Framework/EventGen/HybridXSecAlgorithm.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
class Probe final:public XSecAlgorithmI {
 double amplitude;bool kin,process;
public:
 mutable int density_calls=0,total_calls=0,kin_calls=0,process_calls=0;
 Probe(double a,bool k,bool p):XSecAlgorithmI("diffxsec::DispatchProbe"),amplitude(a),kin(k),process(p){}
 double XSec(const Interaction*,KinePhaseSpace_t k)const override{++density_calls;return amplitude*(k==kPSQ2fE?2.:3.);}
 double Integral(const Interaction*)const override{++total_calls;return amplitude*5.;}
 bool ValidKinematics(const Interaction*)const override{++kin_calls;return kin;}
 bool ValidProcess(const Interaction*)const override{++process_calls;return process;}
};
template<class T>class Owned final:public T {
public:
 Owned(){this->fOwnsSubstruc=true;this->fOwnedSubAlgMp=new AlgMap;}
 void Add(const std::string&key,Algorithm*p){(*this->fOwnedSubAlgMp)[key]=p;}
 ~Owned(){std::set<Algorithm*>seen;for(auto i=this->fOwnedSubAlgMp->begin();i!=this->fOwnedSubAlgMp->end();){if(!seen.insert(i->second).second)i=this->fOwnedSubAlgMp->erase(i);else ++i;}}
};
int main(int argc,char**argv)try{
 if(argc!=4||std::string(argv[1])!="Dispatch"||std::ifstream(argv[3]).good())throw std::runtime_error("native_dispatch Dispatch INPUT NEW_OUTPUT");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("EM");run->EnableBareXSecPreCalc(false);run->BuildTune();
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":\"native composition contract probes\",\"instrumented_children\":true,\"native_density_requested_measure\":\"kPSTlctl\",\"resolved_xml\":{";bool first=true;
 for(auto name:{"CommonParam.xml","NormXSec.xml","XSecLinearCombinations.xml","HybridXSecAlgorithm.xml","master_config.xml","ModelConfiguration.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 int target,probe,normalise,k1,k2,p1,p2,route,hasdefault,skip;double energy,s1,s2,c1,c2;size_t count=0;
 while(in>>target>>probe>>energy>>s1>>s2>>c1>>c2>>normalise>>k1>>k2>>p1>>p2>>route>>hasdefault>>skip){
  if(!std::isfinite(energy)||energy<=0||!std::isfinite(s1)||!std::isfinite(s2)||!std::isfinite(c1)||!std::isfinite(c2)||(normalise!=0&&normalise!=1)||(normalise&&c1+c2==0)||route<0||route>2||(hasdefault!=0&&hasdefault!=1)||(skip!=0&&skip!=1))throw std::runtime_error("Invalid probe row");
  for(int x:{k1,k2,p1,p2})if(x!=0&&x!=1)throw std::runtime_error("Invalid boolean flag");
  InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(2112);Interaction state(init,ProcessInfo(kScQuasiElastic,kIntWeakCC));if(skip)state.SetBit(kISkipProcessChk);
  const std::string key="XSecAlg@Interaction="+state.AsString();
  NormXSec norm;Registry nr;nr.Set("NormScale",s1);norm.Configure(nr);
  Owned<XSecLinearCombinations> linear;auto*l1=new Probe(s1,k1,p1);auto*l2=new Probe(s2,k2,p2);linear.Add(Algorithm::BuildParamVectKey("CrossSection",0),l1);linear.Add(Algorithm::BuildParamVectKey("CrossSection",1),l2);Registry lr;lr.Set("Normalise",bool(normalise));lr.Set(Algorithm::BuildParamVectSizeKey("LinearCoefficients"),2);lr.Set(Algorithm::BuildParamVectSizeKey("CrossSection"),2);
  lr.Set(Algorithm::BuildParamVectKey("LinearCoefficients",0),c1);lr.Set(Algorithm::BuildParamVectKey("LinearCoefficients",1),c2);for(int i=0;i<2;++i)lr.Set(Algorithm::BuildParamVectKey("CrossSection",i),RgAlg("diffxsec::DispatchProbe",std::to_string(i)));linear.Configure(lr);
  double lx=linear.XSec(&state,kPSTlctl),li=linear.Integral(&state);bool lv=linear.ValidProcess(&state);
  Owned<HybridXSecAlgorithm> hybrid;auto*h1=new Probe(s1,k1,p1);auto*h2=new Probe(s2,k2,p2);Registry hr;
  // Keep unselected probes owned without making them registry routes.
  hybrid.Add("ProbeOwnership0",h1);hybrid.Add("ProbeOwnership1",h2);
  if(hasdefault){hybrid.Add("DefaultXSecAlg",h1);hr.Set("DefaultXSecAlg",RgAlg("diffxsec::DispatchProbe","0"));}
  if(route){hybrid.Add(key,route==1?h1:h2);hr.Set(key,RgAlg("diffxsec::DispatchProbe",std::to_string(route-1)));}
  hybrid.Configure(hr);double hx=hybrid.XSec(&state,kPSTlctl),hx2=hybrid.XSec(&state,kPSTlctl),hi=hybrid.Integral(&state);bool hv=hybrid.ValidProcess(&state);
  double nd=norm.XSec(&state,kPSTlctl),nt=norm.Integral(&state);
  for(double v:{nd,nt,lx,li,hx,hx2,hi})if(!std::isfinite(v))throw std::runtime_error("Nonfinite native probe result");
  out<<"{\"norm_density\":"<<nd<<",\"norm_total\":"<<nt<<",\"target_A\":"<<state.InitState().Tgt().A()<<",\"linear_density\":"<<lx<<",\"linear_total\":"<<li<<",\"linear_valid_process\":"<<(lv?"true":"false")<<",\"linear_density_calls\":["<<l1->density_calls<<','<<l2->density_calls<<"],\"linear_total_calls\":["<<l1->total_calls<<','<<l2->total_calls<<"],\"hybrid_density\":"<<hx<<",\"hybrid_repeated_density\":"<<hx2<<",\"hybrid_total\":"<<hi<<",\"hybrid_valid_process\":"<<(hv?"true":"false")<<",\"native_interaction\":"<<quote(state.AsString())<<",\"norm_registry\":";registry(out,norm.GetConfig());out<<",\"linear_registry\":";registry(out,linear.GetConfig());out<<",\"hybrid_registry\":";registry(out,hybrid.GetConfig());out<<"}\n";
  out.flush();std::cout<<"Native dispatch probe progress "<<++count<<'\n'<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete IO");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
