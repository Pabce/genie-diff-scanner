// Independent massive ordinary AR support chart, using native phase-space limits.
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
 if(argc!=4||std::string(argv[1])!="AlvarezRusoGeneralChart"||std::ifstream(argv[3]).good())throw std::runtime_error("coherent_ar_general_chart AlvarezRusoGeneralChart INPUT NEW_OUTPUT");
 auto*run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->SetEventGeneratorList("COHPION");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*alg=dynamic_cast<const XSecAlgorithmI*>(AlgFactory::Instance()->GetAlgorithm("genie::AlvarezRusoCOHPiPXSec","Default"));if(!alg)throw std::runtime_error("Missing AR algorithm");
 std::ifstream in(argv[2]);std::ofstream out(argv[3]);if(!in||!out)throw std::runtime_error("I/O error");out<<std::setprecision(17);alvarezruso::ARConstants c;
 out<<"{\"registry\":";registry(out,alg->GetConfig());out<<",\"resolved_xml\":{";
 bool first=true;for(auto name:{"CommonParam.xml","AlvarezRusoCOHPiPXSec.xml","COHXSecAR.xml","ModelConfiguration.xml","master_config.xml"}){if(!first)out<<',';first=false;out<<quote(name)<<':'<<quote(utils::xml::GetXMLFilePath(name));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";
 double e,scale;int a,z,cc,probe,ne,nq;size_t row=0;
 while(in>>a>>z>>cc>>probe>>e>>ne>>nq>>scale){
  if(a<2||z<0||z>a||(cc!=0&&cc!=1)||(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)||!std::isfinite(e)||e<=0||!std::isfinite(scale)||scale<=0||ne<2||ne>128||nq<2||nq>128)throw std::runtime_error("Invalid explicit chart input");
  const int target=1000000000+z*10000+a*10;
  std::unique_ptr<Interaction>state(cc?Interaction::COHCC(target,probe,probe>0?211:-211,e):Interaction::COHNC(target,probe,111,e));
  const auto&phase=state->PhaseSpace();auto xl=phase.XLim(),yl=phase.YLim();
  const double hb=c.HBar(),mpi=cc?c.PiPMass():c.Pi0Mass(),charged=c.PiPMass(),mn=constants::kNucleonMass;
  const double ml=state->FSPrimLepton()->Mass(),dml=cc?(std::abs(probe)==12?c.ElectronMass():(std::abs(probe)==14?c.MuonMass():c.TauMass())):0.;
  const double lo=std::max(e*(1-yl.max),hb*dml),hi=std::min(e*(1-yl.min),e-hb*mpi);
  std::vector<double>edges={lo,hi};
  for(long double x:{xl.min,xl.max}) {
   // Squared intersections. Keeping both candidates is harmless, as the
   // original unsquared angular support still determines each interval.
   const long double b=ml*ml+2*mn*x*e, d=2*(e+mn*x), aa=d*d-4*e*e;
   const long double rad=(d*b)*(d*b)-aa*(b*b+4*e*e*ml*ml);
   if(rad<=0||aa<=0)continue;
   const long double high=(d*b+std::sqrt(rad))/aa;
   const long double low=(b*b+4*e*e*ml*ml)/(aa*high);
   for(double cut:{static_cast<double>(low),static_cast<double>(high)})if(cut>lo&&cut<hi)edges.push_back(cut);
  }
  for(double kinetic:{.085,.315})for(double mass:{mpi,2*mpi-charged}){
   double root=e-hb*mass-kinetic;if(root>lo&&root<hi)edges.push_back(root);
  }
  std::sort(edges.begin(),edges.end());edges.erase(std::unique(edges.begin(),edges.end()),edges.end());
  std::unique_ptr<gsl_integration_glfixed_table,decltype(&gsl_integration_glfixed_table_free)>er(gsl_integration_glfixed_table_alloc(ne),gsl_integration_glfixed_table_free),qr(gsl_integration_glfixed_table_alloc(nq),gsl_integration_glfixed_table_free);
  if(!er||!qr||e<=phase.Threshold()||hi<=lo)throw std::runtime_error("Unsupported chart profile");
  out<<"{\"energy\":"<<e<<",\"scale\":"<<scale<<",\"edges\":[";
  for(size_t i=0;i<edges.size();++i){if(i)out<<',';out<<edges[i];}out<<"],\"nodes\":[";bool firstnode=true;
  for(size_t k=1;k<edges.size();++k){if(edges[k]<=edges[k-1])continue;
   for(int i=0;i<ne;++i){double el,we;gsl_integration_glfixed_point(edges[k-1],edges[k],i,&el,&we,er.get());
    const double nu=e-el,pl=std::sqrt(std::max(0.,(el-ml)*(el+ml)));
    const double qlo=std::max(2*e*ml*ml/(el+pl)-ml*ml,2*mn*nu*xl.min);
    const double qhi=std::min(2*e*(el+pl)-ml*ml,2*mn*nu*xl.max);
    if(!(qhi>qlo&&pl>0))continue;
    const double tmax=(qhi-qlo)/(scale+qhi-qlo);
    for(int j=0;j<nq;++j){double v,wv;gsl_integration_glfixed_point(0,1,j,&v,&wv,qr.get());double t=tmax*v,q2=qlo+scale*t/(1-t),co=(2*e*el-ml*ml-q2)/(2*e*pl),weight=we*wv*scale*tmax/((1-t)*(1-t)*2*e*pl);
     TLorentzVector lep(pl*std::sqrt(1-co*co),0,pl*co,el);state->KinePtr()->Setx(q2/(2*mn*nu));state->KinePtr()->Sety(nu/e);state->KinePtr()->SetFSLeptonP4(lep);
     if(!alg->ValidProcess(state.get())||!alg->ValidKinematics(state.get())||!std::isfinite(weight)||weight<=0)throw std::runtime_error("Invalid mapped native node");
     if(!firstnode)out<<',';firstnode=false;out<<'['<<el<<','<<co<<','<<q2<<','<<weight<<','<<k-1<<']';
    }
   }
  }
  out<<"]}\n";out.flush();std::cout<<"AR independent native chart checkpoint "<<++row<<" profiles\n"<<std::flush;
 }
 if(!in.eof()||!out)throw std::runtime_error("Incomplete input/output");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
