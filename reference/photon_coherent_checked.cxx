// Ordinary factory PhotonCOHPXSec observer; the linked model owns the density.
#include <cmath>
#include <fstream>
#include <iostream>
#include <TLorentzVector.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/HELepton/XSection/Born.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char**argv)try{
 if(argc!=4||std::string(argv[1])!="Default")throw std::runtime_error("usage: photon_coherent Default INPUT OUTPUT");
 if(std::ifstream(argv[3]).good())throw std::runtime_error("Output exists");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("GHE19_00b_00_000");run->SetEventGeneratorList("HEDIS");run->EnableBareXSecPreCalc(false);run->BuildTune();
 auto*alg=genie::AlgFactory::Instance()->GetAlgorithm("genie::PhotonCOHPXSec","Default");auto*xs=dynamic_cast<const genie::XSecAlgorithmI*>(alg);if(!xs)throw std::runtime_error("Native factory unavailable");
 std::ifstream input(argv[2]);std::ofstream out(argv[3]);if(!input||!out)throw std::runtime_error("IO failure");out<<std::setprecision(17);
 out<<"{\"algorithm\":"<<quote(alg->Id().Name())<<",\"registry\":";registry(out,alg->GetConfig());out<<",\"integrator_registry\":";registry(out,alg->SubAlg("XSec-Integrator")->GetConfig());
 using namespace genie::constants;
 out<<",\"born_constants\":["<<kGF<<','<<kMw<<','<<kMz<<','<<genie::PDGLibrary::Instance()->Find(-24)->Width()<<','<<genie::PDGLibrary::Instance()->Find(23)->Width()<<"],\"other_constants\":["<<kProtonMass<<','<<kNeutronMass<<','<<kElectronMass<<','<<kMuonMass<<','<<kTauMass<<','<<genie::units::fermi<<"],\"resolved_xml\":{";
 bool first=true;for(auto n:{"CommonParam.xml","master_config.xml","PhotonCOHPXSec.xml","HELeptonXSec.xml"}){if(!first)out<<',';first=false;out<<quote(n)<<':'<<quote(genie::utils::xml::GetXMLFilePath(n));}out<<"},\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";int target,probe,free;double energy,n1,n2,n3;size_t count=0;genie::Born helper;
 while(input>>target>>probe>>energy>>n1>>n2>>n3>>free){
  if(!std::isfinite(energy)||energy<=0||!std::isfinite(n1)||!std::isfinite(n2)||!std::isfinite(n3)||n1< -1||n1>1||n2<0||n2>1||n3<0||n3>1||(free!=0&&free!=1))throw std::runtime_error("Invalid native-chart row");
  if(std::abs(probe)!=12&&std::abs(probe)!=14&&std::abs(probe)!=16)throw std::runtime_error("Explicit signed-neutrino flavor required");
  if(target/100000000!=10)throw std::runtime_error("Explicit ion required");
  const int decodedA=(target/10)%1000,decodedZ=(target/10000)%1000;
  if(decodedA<=0||decodedZ<0||decodedZ>decodedA||!genie::PDGLibrary::Instance()->Find(target))throw std::runtime_error("Malformed or unavailable native ion");
  genie::InitialState init(target,probe);init.SetProbeP4(TLorentzVector(0,0,energy,energy));init.TgtPtr()->SetHitNucPdg(0);genie::ProcessInfo proc(genie::kScPhotonCoherent,genie::kIntWeakCC);genie::Interaction state(init,proc);state.KinePtr()->SetKV(genie::kKVn1,n1);state.KinePtr()->SetKV(genie::kKVn2,n2);state.KinePtr()->SetKV(genie::kKVn3,n3);if(free)state.SetBit(genie::kIAssumeFreeNucleon);
  double value=xs->XSec(&state,genie::kPSn1n2n3fE);if(!std::isfinite(value))throw std::runtime_error("Nonfinite native density; preserve undefined chart separately");
  const int A=init.Tgt().A(),Z=init.Tgt().Z();if(A<=0||Z<0||Z>A)throw std::runtime_error("Malformed ion");
  const double ml=std::abs(probe)==12?kElectronMass:std::abs(probe)==14?kMuonMass:kTauMass;
  const double mass=Z*kProtonMass+(A-Z)*kNeutronMass, threshold=ml+kMw;
  const double delta=std::pow(2*energy*mass-threshold*threshold,2)-4*std::pow(mass*threshold,2);
  out<<"{\"value\":"<<value<<",\"A\":"<<A<<",\"Z\":"<<Z<<",\"lepton_mass\":"<<ml<<",\"target_mass\":"<<mass<<",\"delta\":"<<delta<<",\"valid_process\":"<<(xs->ValidProcess(&state)?"true":"false");
  if(delta>=0){
   const double low=energy/(2*energy+mass)*(threshold*threshold+2*energy*mass-std::sqrt(delta));
   const double high=energy/(2*energy+mass)*(threshold*threshold+2*energy*mass+std::sqrt(delta));
   const double s12=std::exp(std::log(low)+(std::log(high)-std::log(low))*n2);
   const double qlow=s12*s12*mass/2/energy/(2*energy*mass-s12),qhigh=s12-threshold*threshold;
   const double q2=std::exp(std::log(qlow)+(std::log(qhigh)-std::log(qlow))*n3),s=s12-q2;
   const double s13=s12/2*((1+kMw2/s-ml*ml/s)-std::sqrt(helper.Lambda(1,kMw2/s,ml*ml/s))*n1);
   const double mt=helper.PXSecPhoton_T(s12,s13,q2,ml*ml),mlong=helper.PXSecPhoton_L(s12,s13,q2,ml*ml);
   if(!std::isfinite(s12)||!std::isfinite(s13)||!std::isfinite(q2)||!std::isfinite(mt)||!std::isfinite(mlong))throw std::runtime_error("Nonfinite independent Born diagnostic");
   out<<",\"geometry\":["<<s12<<','<<s13<<','<<q2<<"],\"born\":["<<mt<<','<<mlong<<']';
  }else out<<",\"geometry\":null,\"born\":null";
  out<<"}\n";
  if(++count%50==0){out.flush();std::cout<<"PhotonCOH native progress "<<count<<'\n'<<std::flush;}
 }
 if(!input.eof()||!out)throw std::runtime_error("Incomplete IO");out.flush();std::cout<<"PhotonCOH native complete "<<count<<'\n'<<std::flush;return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
