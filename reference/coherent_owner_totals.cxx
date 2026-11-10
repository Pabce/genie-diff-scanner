// Read-only coherent/diffractive owner totals and literal ROOT replay observer.
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <Math/AdaptiveIntegratorMultiDim.h>
#include <Math/Integrator.h>
#include <Math/IntegratorMultiDim.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/Interaction/ProcessInfo.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Numerical/GSLUtils.h"
#define private public
#include "Physics/XSectionIntegration/GSLXSecFunc.h"
#undef private
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
using namespace genie::utils::gsl;

struct CountedMulti : ROOT::Math::IBaseFunctionMultiDim {
 const ROOT::Math::IBaseFunctionMultiDim& function;
 unsigned long long& calls;
 CountedMulti(const ROOT::Math::IBaseFunctionMultiDim& f, unsigned long long& count):function(f),calls(count){}
 unsigned int NDim() const override {return function.NDim();}
 CountedMulti* Clone() const override {return new CountedMulti(function,calls);}
 double DoEval(const double* point) const override {++calls;return function(point);}
};

struct AngularRecord {double el,value,error;int status;unsigned long long calls;};
struct CountedAR : dXSec_dElep_AR {
 std::vector<AngularRecord>& records;
 mutable unsigned long long calls=0;
 std::unique_ptr<CountedMulti> counted;
 CountedAR(const XSecAlgorithmI* model,const Interaction* state,const std::string& type,double tolerance,
           unsigned max,std::vector<AngularRecord>& output)
   :dXSec_dElep_AR(model,state,type,tolerance,max),records(output) {
  counted=std::make_unique<CountedMulti>(*func,calls);
  integrator.SetFunction(*counted);
 }
 CountedAR* Clone() const override {return new CountedAR(fModel,fInteraction,fGSLIntegratorType,fGSLRelTol,fGSLMaxCalls,records);}
 double DoEval(double el) const override {
  auto before=calls;
  double value=dXSec_dElep_AR::DoEval(el);
  records.push_back({el,value,integrator.Error(),integrator.Status(),calls-before});
  return value;
 }
};

void number(std::ostream& out,double value){if(std::isfinite(value))out<<value;else out<<"null";}

int main(int argc,char** argv) try {
 if(argc!=5||std::ifstream(argv[4]).good())throw std::runtime_error("usage: ALGORITHM TUNE INPUT NEW_OUTPUT");
 std::string name=argv[1];
 const bool rs=name=="ReinSehgalCOHPiPXSec",bs=name=="BergerSehgalCOHPiPXSec2015";
 const bool fm=name=="BergerSehgalFMCOHPiPXSec2015",ar=name=="AlvarezRusoCOHPiPXSec",dfr=name=="ReinDFRPXSec";
 if(!(rs||bs||fm||ar||dfr))throw std::runtime_error("unsupported algorithm");
 auto* opts=RunOpt::Instance();opts->SetTuneName(argv[2]);opts->SetEventGeneratorList(dfr?"DFR":"COHPION");opts->EnableBareXSecPreCalc(false);opts->BuildTune();
 std::ifstream in(argv[3]);std::ofstream out(argv[4]);out<<std::setprecision(17);
 int target,probe,cc,max_override;double e,relative_override;std::string kind_override,configuration;
 if(!(in>>target>>probe>>cc>>e>>max_override>>relative_override>>kind_override>>configuration))throw std::runtime_error("one explicit owner row required");
 const std::string id="genie::"+name;
 auto* pool=AlgConfigPool::Instance();
 const std::string owner=ar?"genie::COHXSecAR":dfr?"genie::DFRXSec":"genie::COHXSec";
 if(max_override>0||relative_override>0||kind_override!="default") {
  auto* reg=pool->FindRegistry(owner,configuration);reg->UnLock();reg->InhibitItemLocks();
  if(max_override>0)reg->Set("gsl-max-eval",max_override);
  if(relative_override>0)reg->Set("gsl-relative-tolerance",relative_override);
  if(kind_override!="default")reg->Set("gsl-integration-type",kind_override);
  reg->RestoreItemLocks();reg->Lock();
 }
 auto* model=dynamic_cast<const XSecAlgorithmI*>(AlgFactory::Instance()->GetAlgorithm(id,configuration));
 if(!model)throw std::runtime_error("missing native model");
 auto* alg=model->SubAlg("XSec-Integrator");
 if(alg->Id().Name()!=owner||alg->Id().Config()!=configuration)throw std::runtime_error("unexpected resolved owner");
 const auto& cfg=alg->GetConfig();
 out<<"{\"model_registry\":";registry(out,model->GetConfig());out<<",\"owner_registry\":";registry(out,cfg);
 out<<",\"resolved_xml\":{";bool first=true;
 for(const auto& file:std::vector<std::string>{"CommonParam.xml",name+".xml",owner.substr(7)+".xml","ModelConfiguration.xml","master_config.xml"}) {
  if(!first)out<<',';first=false;out<<quote(file)<<':'<<quote(utils::xml::GetXMLFilePath(file));
 }
 out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";out.flush();
 auto make=[&](){
  const int pion=cc?(probe>0?211:-211):111;
  if(dfr){
   std::unique_ptr<Interaction> result(Interaction::DFRCC(target,2212,probe,e));
   if(!cc)result->SetProcInfo(ProcessInfo(kScDiffractive,kIntWeakNC));
   return result;
  }
  return std::unique_ptr<Interaction>(cc?Interaction::COHCC(target,probe,pion,e):Interaction::COHNC(target,probe,pion,e));
 };
 auto literal=make(),replay=make();
 const auto& phase=replay->PhaseSpace();
 const bool allowed=model->ValidProcess(replay.get())&&phase.IsAboveThreshold();
 if(ar&&cfg.Exists("split-integral")&&!cfg.GetBool("split-integral"))throw std::runtime_error("uninitialized native unsplit factor");
 const double actual=model->Integral(literal.get());
 out<<"{\"phase\":\"owning\",\"value\":";number(out,actual);out<<"}\n";out.flush();
 std::cout<<"owner call completed for "<<name<<'\n'<<std::flush;
 double value=0,error=0;int status=0;unsigned resolved_cap=0;unsigned long long calls=0;
 std::vector<AngularRecord> inner;
 if(allowed) {
  const std::string type=cfg.GetString("gsl-integration-type");
  const double tol=cfg.GetDouble("gsl-relative-tolerance");
  const unsigned max=(cfg.Exists("gsl-max-eval")?cfg.GetInt("gsl-max-eval"):(ar?4000:500000));
  const unsigned min=ar?0:(cfg.Exists("gsl-min-eval")?cfg.GetInt("gsl-min-eval"):5000);
  const auto xl=phase.XLim(),yl=phase.YLim();replay->SetBit(kISkipProcessChk);
  if(ar) {
   CountedAR function(model,replay.get(),type,tol,max,inner);
   ROOT::Math::Integrator ig(function,ROOT::Math::IntegrationOneDim::kADAPTIVE,1.,tol,1000,2);
   value=ig.Integral((1-yl.max)*e,(1-yl.min)*e);error=ig.Error();status=ig.Status();calls=ig.NEval();
  } else {
   std::unique_ptr<ROOT::Math::IBaseFunctionMultiDim> f;
   double lo[3]={xl.min,yl.min,controls::kASmallNum},hi[3]={xl.max,yl.max,0.};
   if(rs)f=std::make_unique<d2XSec_dxdy_E>(model,replay.get());
   if(bs)f=std::make_unique<d2XSec_dQ2dy_E>(model,replay.get());
   if(fm)f=std::make_unique<d2XSec_dQ2dydt_E>(model,replay.get());
   if(dfr)f=std::make_unique<d3XSec_dxdydt_E>(model,replay.get());
   if(bs||fm){lo[0]=controls::kASmallNum;hi[0]=cfg.GetDouble("COH-Q2-max");}
   if(fm||dfr)hi[2]=cfg.GetDouble(fm?"COH-t-max":"DFR-t-max");
   CountedMulti function(*f,calls);
   auto mode=IntegrationNDimTypeFromString(type);
   std::unique_ptr<ROOT::Math::IntegratorMultiDim> ig;
   if(rs||dfr)ig=std::make_unique<ROOT::Math::IntegratorMultiDim>(function,mode,1.,tol,max);
   else {ig=std::make_unique<ROOT::Math::IntegratorMultiDim>(mode);ig->SetRelTolerance(tol);ig->SetFunction(function);}
   if(mode==ROOT::Math::IntegrationMultiDim::kADAPTIVE)
    dynamic_cast<ROOT::Math::AdaptiveIntegratorMultiDim*>(ig->GetIntegrator())->SetMinPts(min);
   resolved_cap=ig->Options().NCalls();value=ig->Integral(lo,hi);error=ig->Error();status=ig->Status();
  }
 }
 const double scale=1e-38*units::cm2;
 out<<"{\"allowed\":"<<(allowed?"true":"false")<<",\"owning\":";number(out,actual);
 out<<",\"replay\":";number(out,value*scale);out<<",\"replay_error\":";number(out,error*scale);
 out<<",\"replay_status\":"<<status<<",\"callbacks\":"<<calls<<",\"resolved_cap\":"<<resolved_cap<<",\"inner\":[";
 first=true;
 for(const auto& row:inner){if(!first)out<<',';first=false;out<<'['<<row.el<<',';number(out,row.value*scale);out<<',';number(out,row.error*scale);out<<','<<row.status<<','<<row.calls<<']';}
 out<<"]}\n";out.flush();
 if(!out)throw std::runtime_error("output failure");
 return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 2;}
