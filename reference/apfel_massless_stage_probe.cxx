// Development stage observer: independent executable; original observer untouched.
// Explicit ordinary named LHAPDF asset; no GENIE or production calls.
#include <APFEL/APFEL.h>
#include <LHAPDF/LHAPDF.h>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
extern "C" void apfel_massless_stage_probe_(double*,double*);
int main() try {
  std::string set,current,target;int sign,n;
  double xmin,mw,mz,sin2,rho;
  std::array<double,9> ckm;
  if(!(std::cin>>set>>current>>target>>sign>>xmin>>mw>>mz>>sin2>>rho))
    throw std::runtime_error("Incomplete profile");
  for(auto&v:ckm)if(!(std::cin>>v)||!std::isfinite(v))throw std::runtime_error("Invalid CKM");
  if(!(std::cin>>n)||n!=1)throw std::runtime_error("Invalid point count");
  if((current!="CC"&&current!="NC")||(target!="proton"&&target!="neutron")||(sign!=1&&sign!=-1)
      ||!(xmin>0&&xmin<.1)||!(mw>0&&mz>0)||rho==-1)
    throw std::runtime_error("Invalid profile");
  double angle=rho==0?sin2:1-std::pow(mw,2)/std::pow(mz,2)/(1+rho);
  if(!(angle>0&&angle<1))throw std::runtime_error("Invalid weak angle");
  std::unique_ptr<LHAPDF::PDF> pdf(LHAPDF::mkPDF(set,0));
  APFEL::EnableWelcomeMessage(false);
  APFEL::SetPDFSet(set);APFEL::SetReplica(0);APFEL::SetMassScheme("ZM-VFNS");
  APFEL::SetPoleMasses(pdf->quarkMass(4),pdf->quarkMass(5),pdf->quarkMass(5)+.1);
  APFEL::SetQLimits(1.,std::sqrt(1e9));
  APFEL::SetMaxFlavourPDFs(6);APFEL::SetMaxFlavourAlpha(6);
  APFEL::SetNumberOfGrids(3);APFEL::SetGridParameters(1,90,3,xmin);
  APFEL::SetGridParameters(2,50,5,.1);APFEL::SetGridParameters(3,40,5,.8);
  APFEL::SetPerturbativeOrder(1);APFEL::SetAlphaQCDRef(pdf->alphasQ(mz),mz);
  APFEL::SetProtonMass(.938272081);APFEL::SetWMass(mw);APFEL::SetZMass(mz);APFEL::SetSin2ThetaW(angle);
  APFEL::SetCKM(ckm[0],ckm[1],ckm[2],ckm[3],ckm[4],ckm[5],ckm[6],ckm[7],ckm[8]);
  APFEL::SetProjectileDIS(sign==1?"neutrino":"antineutrino");
  APFEL::SetProcessDIS(current);APFEL::SetTargetDIS(target);APFEL::InitializeAPFEL_DIS();
  std::cout<<std::setprecision(17);
  double previous=-1;
  for(int i=0;i<n;++i){
    double q2,x;if(!(std::cin>>q2>>x)||!(q2>=1&&q2<=1e9)||!(x>=xmin&&x<=1))throw std::runtime_error("Invalid point");
    if(q2!=previous){double q=std::sqrt(q2);APFEL::SetAlphaQCDRef(pdf->alphasQ(q),q);APFEL::ComputeStructureFunctionsAPFEL(q,q);previous=q2;}
    double norm=current=="CC"?1.:2/std::pow(q2/(q2+mz*mz)/4/angle/(1-angle),2);
    std::array<double,12> c={APFEL::F2light(x),APFEL::FLlight(x),APFEL::F3light(x),
      APFEL::F2charm(x),APFEL::FLcharm(x),APFEL::F3charm(x),APFEL::F2bottom(x),APFEL::FLbottom(x),APFEL::F3bottom(x),
      APFEL::F2top(x),APFEL::FLtop(x),APFEL::F3top(x)};
    double f2=norm*APFEL::F2total(x),fl=norm*APFEL::FLtotal(x),f3=sign*norm*APFEL::F3total(x)/x;
    std::cout<<"{\"q2\":"<<q2<<",\"x\":"<<x<<",\"sf\":["<<(f2-fl)/2/x<<','<<f2<<','<<f3<<"],\"components\":[";
    for(size_t j=0;j<c.size();++j){if(j)std::cout<<',';if(!std::isfinite(c[j]))throw std::runtime_error("Nonfinite component");std::cout<<c[j];}
    std::cout<<"]}"<<std::endl;
    apfel_massless_stage_probe_(&q2,&x);
    std::array<double,4> after={APFEL::F3light(x),APFEL::F3charm(x),APFEL::F3bottom(x),APFEL::F3top(x)};
    for(int h=0;h<4;++h) if(after[h]!=c[3*h+2]) throw std::runtime_error("Probe changed final structure functions");
    std::cout<<"{\"public_after_probe_identical\":true}"<<std::endl;
  }
  std::string trailing;if(std::cin>>trailing)throw std::runtime_error("Unexpected trailing input");
  return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
