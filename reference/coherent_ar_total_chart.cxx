// Independent NC full-support chart observer. Native phase space and GSL rules;
// no current, wave, XSec or Integral call. Only C12 +14 NC is claimed here.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <vector>
#include <gsl/gsl_integration.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Interaction/KPhaseSpace.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Framework/Conventions/Constants.h"
#include "Physics/Coherent/XSection/ARConstants.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
using namespace genie;
int main(int argc,char**argv)try{
 if(argc!=4||std::string(argv[1])!="AlvarezRusoTotalChart"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_ar_total_chart AlvarezRusoTotalChart INPUT NEW_OUTPUT");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*alg=dynamic_cast<const XSecAlgorithmI*>(AlgFactory::Instance()->GetAlgorithm("genie::AlvarezRusoCOHPiPXSec","Default"));if(!alg)throw std::runtime_error("Missing AR algorithm");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);alvarezruso::ARConstants c;
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","AlvarezRusoCOHPiPXSec.xml","COHXSecAR.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 double e,scale;int ne,nq;size_t row=0;
 while(in>>e>>ne>>nq>>scale){
  if(!std::isfinite(e)||e<=0||!std::isfinite(scale)||scale<=0||ne<2||ne>128||nq<2||nq>128)throw std::runtime_error("Invalid explicit chart input");
  std::unique_ptr<Interaction>state(Interaction::COHNC(1000060120,14,111,e));
  const auto&phase=state->PhaseSpace();auto xl=phase.XLim(),yl=phase.YLim();
  const double hb=c.HBar(),mpi=c.Pi0Mass(),charged=c.PiPMass(),mn=constants::kNucleonMass;
  const double lo=std::max(e*(1-yl.max),0.),hi=std::min(e*(1-yl.min),e-hb*mpi);
  std::vector<double>edges={lo,hi};
  // Intersect 4 E El with 2 Mn (E-El) xmax. The NC lower physical Q2 is zero.
  double cut=mn*xl.max*e/(2*e+mn*xl.max);if(cut>lo&&cut<hi)edges.push_back(cut);
  for(double kinetic:{.085,.315})for(double mass:{mpi,2*mpi-charged}){
   double root=e-hb*mass-kinetic;if(root>lo&&root<hi)edges.push_back(root);
  }
  std::sort(edges.begin(),edges.end());
  std::unique_ptr<gsl_integration_glfixed_table,decltype(&gsl_integration_glfixed_table_free)>er(gsl_integration_glfixed_table_alloc(ne),gsl_integration_glfixed_table_free),qr(gsl_integration_glfixed_table_alloc(nq),gsl_integration_glfixed_table_free);
  if(!er||!qr||e<=phase.Threshold()||hi<=lo)throw std::runtime_error("Unsupported chart profile");
  out<<"{\"energy\":"<<e<<",\"scale\":"<<scale<<",\"edges\":[";
  for(size_t i=0;i<edges.size();++i){if(i)out<<',';out<<edges[i];}out<<"],\"nodes\":[";bool firstnode=true;
  for(size_t k=1;k<edges.size();++k){if(edges[k]<=edges[k-1])continue;
   for(int i=0;i<ne;++i){double el,we;gsl_integration_glfixed_point(edges[k-1],edges[k],i,&el,&we,er.get());
    const double nu=e-el,qlo=2*mn*nu*xl.min,qhi=std::min(4*e*el,2*mn*nu*xl.max),tmax=(qhi-qlo)/(scale+qhi-qlo);
    for(int j=0;j<nq;++j){double v,wv;gsl_integration_glfixed_point(0,1,j,&v,&wv,qr.get());double t=tmax*v,q2=qlo+scale*t/(1-t),co=1-q2/(2*e*el),weight=we*wv*scale*tmax/((1-t)*(1-t)*2*e*el);
     TLorentzVector lep(el*std::sqrt(1-co*co),0,el*co,el);state->KinePtr()->Setx(q2/(2*mn*nu));state->KinePtr()->Sety(nu/e);state->KinePtr()->SetFSLeptonP4(lep);
     if(!alg->ValidProcess(state.get())||!alg->ValidKinematics(state.get())||!std::isfinite(weight)||weight<=0)throw std::runtime_error("Invalid mapped native node");
     if(!firstnode)out<<',';firstnode=false;out<<'['<<el<<','<<co<<','<<q2<<','<<weight<<']';
    }
   }
  }
  out<<"]}\n";out.flush();std::cout<<"AR independent native chart checkpoint "<<++row<<" profiles\n"<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
