// Native-only HELepton owner, callback and cache observer. No event generation.
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <Math/Functor.h>
#include <Math/IntegratorMultiDim.h>
#include <Math/VirtualIntegrator.h>
#include <TLorentzVector.h>
#include <TMath.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Conventions/Units.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Numerical/GSLUtils.h"
#include "Framework/Numerical/Spline.h"
#include "Framework/ParticleData/PDGCodes.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XSecSplineList.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/HELepton/XSection/Born.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace {
constexpr const char* kTune = "GHE19_00b_00_000";
void number(std::ostream& out, double x) {
  if (std::isfinite(x)) out << x;
  else out << "null";
}
const char* number_status(double x) {
  if (std::isnan(x)) return "nan";
  if (std::isinf(x)) return x>0 ? "+inf" : "-inf";
  return "finite";
}
template<class T>
void set_registry(Registry* registry, const std::string& key, const T& value) {
  registry->UnLock();
  registry->InhibitItemLocks();
  registry->Set(key,value);
  registry->RestoreItemLocks();
  registry->Lock();
}
std::string escape_xml(std::string key) {
  std::string output;
  for (char c:key) {
    if (c=='&') output += "&amp;";
    else if (c=='<') output += "&lt;";
    else if (c=='"') output += "&quot;";
    else output += c;
  }
  return output;
}
void coherent_geometry(std::ostream& out, const Interaction& state, double n1,double n2,double n3) {
  using namespace genie::constants;
  Born born;
  auto& init=state.InitState();
  const int probe=std::abs(init.ProbePdg());
  const double ml=probe==12?kElectronMass:probe==14?kMuonMass:probe==16?kTauMass:0.;
  const double E=init.ProbeE(kRfLab);
  const int Z=init.Tgt().Z(),A=init.Tgt().A();
  const double M=Z*kProtonMass+(A-Z)*kNeutronMass;
  const double mL=ml+kMw;
  const double delta=TMath::Power(2.*E*M-mL*mL,2)-4.*TMath::Power(M*mL,2);
  const double slo=E/(2.*E+M)*(mL*mL+2.*E*M-TMath::Sqrt(delta));
  const double shi=E/(2.*E+M)*(mL*mL+2.*E*M+TMath::Sqrt(delta));
  const double logs=TMath::Log(shi)-TMath::Log(slo);
  const double s12=TMath::Exp(TMath::Log(slo)+logs*n2);
  const double qlo=TMath::Power(s12,2)*M/2./E/(2.*E*M-s12);
  const double qhi=s12-mL*mL;
  const double logq=TMath::Log(qhi)-TMath::Log(qlo);
  const double q=TMath::Exp(TMath::Log(qlo)+logq*n3);
  const double S=s12-q;
  const double lam=born.Lambda(1.,kMw2/S,ml*ml/S);
  const double s13=s12/2.*((1.+kMw2/S-ml*ml/S)-TMath::Sqrt(lam)*n1);
  const double mt=born.PXSecPhoton_T(s12,s13,q,ml*ml);
  const double mlon=born.PXSecPhoton_L(s12,s13,q,ml*ml);
  const double a=.523*units::fermi,r0=1.126*units::fermi*TMath::Power(A,1./3.);
  const double Q=TMath::Sqrt(q),coth=1./TMath::TanH(kPi*Q*a);
  double ff=3.*kPi*a/(TMath::Power(r0,2)+TMath::Power(kPi*a,2))/(Q*r0*TMath::SinH(kPi*Q*a));
  ff*=kPi*a*coth*TMath::Sin(Q*r0)-r0*TMath::Cos(Q*r0);
  out << ",\"geometry\":[";
  bool first=true;
  for (double v:{M,delta,slo,shi,s12,qlo,qhi,q,lam,s13,mt,mlon,ff*ff}) {
    if (!first) out << ',';
    first=false;
    number(out,v);
  }
  out << ']';
}

void metadata(std::ostream& out, const Algorithm* alg, const Algorithm* integrator) {
  out << "{\"algorithm\":" << quote(alg->Id().Name()) << ",\"registry\":";
  registry(out,alg->GetConfig());
  if (integrator) {
    out << ",\"integrator_registry\":";
    registry(out,integrator->GetConfig());
  }
  out << ",\"resolved_xml\":{";
  bool first=true;
  for (const auto& name:{alg->Id().Name().substr(7)+".xml",std::string("HELeptonXSec.xml"),
                        std::string("CommonParam.xml"),std::string("master_config.xml")}) {
    if (!first) out << ',';
    first=false;
    out << quote(name) << ':' << quote(utils::xml::GetXMLFilePath(name));
  }
  out << "},\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t i=0;i<_dyld_image_count();++i) {
    if (i) out << ',';
    out << quote(_dyld_get_image_name(i));
  }
#endif
  out << "]}\n";
}
}

int main(int argc,char** argv) try {
  if (argc<5) throw std::runtime_error("MODEL MODE INPUT OUTPUT [KEY=VALUE]");
  const std::string model=argv[1],mode=argv[2];
  const bool glres=model=="GLRESPXSec",electron=glres||model=="HENuElPXSec";
  const bool res=model=="PhotonRESPXSec",coh=model=="PhotonCOHPXSec",h3=model=="H3AMNuGammaPXSec";
  const bool aggregate=mode=="weighted-projection";
  if (!(electron||res||coh||h3) || (mode!="points"&&mode!="owner"&&mode!="cache"&&
      mode!="cache-build"&&mode!="physical-points"&&mode!="geometry"&&!aggregate))
    throw std::runtime_error("Invalid model/mode");
  if (std::ifstream(argv[4]).good()) throw std::runtime_error("Output exists");
  auto* run=RunOpt::Instance();
  std::string tune=h3?"G21_11a_00_000":kTune;
  for (int i=5;i<argc;++i) {
    const std::string arg=argv[i];
    if (arg.rfind("Tune=",0)==0) tune=arg.substr(5);
  }
  run->SetTuneName(tune);
  run->SetEventGeneratorList(h3?"AMNuGamma":"HEDIS");
  run->EnableBareXSecPreCalc(false);
  run->BuildTune();
  auto* pool=AlgConfigPool::Instance();
  auto* model_cfg=pool->FindRegistry("genie::"+model,"Default");
  auto* integrator_cfg=pool->FindRegistry("genie::HELeptonXSec","Default");
  if (!model_cfg||(!h3&&!integrator_cfg)) throw std::runtime_error("Missing configuration");
  std::string cache_file;
  for (int i=5;i<argc;++i) {
    const std::string arg=argv[i];
    const auto pos=arg.find('=');
    if (pos==std::string::npos) throw std::runtime_error("Malformed override");
    const std::string key=arg.substr(0,pos),val=arg.substr(pos+1);
    if (key=="Tune") continue;
    if (key=="gsl-integration-type") set_registry(integrator_cfg,key,val);
    else if (key=="gsl-max-eval") set_registry(integrator_cfg,key,std::stoi(val));
    else if (key=="CacheXml"&&(mode=="cache"||mode=="cache-build")) cache_file=val;
    else if (key=="PHOTON_SF_DATA_PATH"&&res) {
      if (setenv(key.c_str(),val.c_str(),1)!=0) throw std::runtime_error("Cannot bind SF asset");
    } else if ((glres&&key=="Xsec-Wmin")||
               (res&&(key=="Xsec-Wmin"||key=="Q2Grid-Min"||key=="XGrid-Min"))||
               (h3&&key=="AMNuGamma-Gw")) set_registry(model_cfg,key,std::stod(val));
    else throw std::runtime_error("Unexpected override "+key);
  }
  auto* alg=AlgFactory::Instance()->GetAlgorithm("genie::"+model,"Default");
  auto* xs=dynamic_cast<const XSecAlgorithmI*>(alg);
  if (!xs) throw std::runtime_error("Missing native XSecAlgorithmI");
  auto* integration=h3?nullptr:alg->SubAlg("XSec-Integrator");
  std::ifstream input(argv[3]);
  std::ofstream out(argv[4]);
  if (!input||!out) throw std::runtime_error("IO setup failure");
  out << std::setprecision(17);
  metadata(out,alg,integration);
  auto* cache=XSecSplineList::Instance();
  if (!h3) cache->SetCurrentTune(tune);
  int target,hit,probe,current,final,free;
  double energy,a,b,c,px,py,pz;
  size_t row=0,chunk_count=0,bad=0;
  long double chunk_value=0,chunk_weight=0;
  auto flush_chunk=[&](){
    if (!chunk_count) return;
    out << "{\"first\":" << row-chunk_count << ",\"count\":" << chunk_count
        << ",\"nonfinite\":" << bad << ",\"weight\":" << static_cast<double>(chunk_weight)
        << ",\"weighted_value\":" << static_cast<double>(chunk_value) << "}\n";
    out.flush();
    chunk_count=bad=0;
    chunk_value=chunk_weight=0;
  };
  while (input>>target>>hit>>probe>>current>>final>>energy>>a>>b>>c>>free>>px>>py>>pz) {
    InitialState init(target,probe);
    const double pm=mode=="physical-points"?PDGLibrary::Instance()->Find(probe)->Mass():0;
    if (pm>energy) throw std::runtime_error("Energy below explicit probe mass");
    init.SetProbeP4(TLorentzVector(0,0,pm==0?energy:std::sqrt((energy-pm)*(energy+pm)),energy));
    init.TgtPtr()->SetHitNucPdg(hit);
    if (hit) {
      const double mass=PDGLibrary::Instance()->Find(hit)->Mass();
      init.TgtPtr()->SetHitNucP4(TLorentzVector(px,py,pz,std::hypot(std::hypot(px,py),std::hypot(pz,mass))));
    }
    const auto scattering=electron?kScGlashowResonance:res?kScPhotonResonance:coh?kScPhotonCoherent:kScAMNuGamma;
    const InteractionType_t currents[]={kIntNull,kIntWeakCC,kIntWeakNC,kIntEM,kIntWeakMix,kIntDarkMatter};
    if (current<1||current>5) throw std::runtime_error("Unknown explicit current code");
    Interaction state(init,ProcessInfo(scattering,currents[current]));
    if (h3 && hit && target<1000000000) {
      // Interaction::AMNuGamma installs the explicit hit after construction.
      const double mass=PDGLibrary::Instance()->Find(hit)->Mass();
      state.InitStatePtr()->TgtPtr()->SetHitNucPdg(hit);
      state.InitStatePtr()->TgtPtr()->SetHitNucP4(
        TLorentzVector(px,py,pz,std::hypot(std::hypot(px,py),std::hypot(pz,mass))));
    }
    if (final) state.ExclTagPtr()->SetFinalLepton(final);
    state.KinePtr()->SetKV(kKVn1,a);
    state.KinePtr()->SetKV(kKVn2,b);
    state.KinePtr()->SetKV(kKVn3,c);
    if (free) state.SetBit(electron?kIAssumeFreeElectron:kIAssumeFreeNucleon);
    const auto chart=h3?kPSQ2fE:coh?kPSn1n2n3fE:kPSn1n2fE;
    const bool valid=xs->ValidProcess(&state);
    if (aggregate) {
      double weight;
      if (!(input>>weight)||!std::isfinite(weight)||weight<0||!valid)
        throw std::runtime_error("Invalid weighted projection node");
      const double value=xs->XSec(&state,chart);
      if (std::isfinite(value)) chunk_value+=static_cast<long double>(value)*weight;
      else ++bad;
      chunk_weight+=weight;
      ++row;
      if (++chunk_count==1024) flush_chunk();
      if (row%100000==0) std::cout << model << " projected native densities " << row << std::endl;
      continue;
    }
    out << "{\"row\":" << row << ",\"valid_process\":" << (valid?"true":"false")
        << ",\"Z\":" << state.InitState().Tgt().Z() << ",\"N\":" << state.InitState().Tgt().N();
    if (h3) {
      out << ",\"hit_rest_energy\":" << state.InitState().ProbeE(kRfHitNucRest)
          << ",\"total\":" << xs->Integral(&state)
          << ",\"placeholder\":" << xs->XSec(&state,chart);
    } else if (mode=="points"||mode=="physical-points"||mode=="geometry") {
      const double value=xs->XSec(&state,chart);
      out << ",\"value\":"; number(out,value);
      out << ",\"numeric\":" << quote(number_status(value));
      if (mode=="geometry"&&coh) coherent_geometry(out,state,a,b,c);
    } else {
      const double threshold=state.PhaseSpace().Threshold();
      const bool open=state.PhaseSpace().IsAboveThreshold();
      out << ",\"threshold\":" << threshold << ",\"open\":" << (open?"true":"false");
      if (mode=="cache-build") {
        if (!valid||!open||cache_file.empty()||(!glres&&!res)||row!=0)
          throw std::runtime_error("Generated cache requires one valid pion row");
        Interaction cloned(state);
        cloned.InitStatePtr()->TgtPtr()->SetId(hit==2112?kPdgTgtFreeN:kPdgTgtFreeP);
        cache->SetLogE(false);
        cache->CreateSpline(xs,&cloned,5,.8*energy,1.2*energy);
        if (!cache->SplineExists(xs,&cloned)) throw std::runtime_error("Native spline construction failed");
        cache->SaveAsXml(cache_file+".before",false);
        out << ",\"lookup_key\":" << quote(cache->BuildSplineKey(xs,&cloned))
            << ",\"initial_spline\":" << cache->GetSpline(xs,&cloned)->Evaluate(energy)
            << ",\"initial_cached\":" << xs->Integral(&state);
        auto changed=alg->GetConfig();
        set_registry(&changed,"Xsec-Wmin",glres?100.:1000.);
        const_cast<XSecAlgorithmI*>(xs)->Configure(changed);
        out << ",\"stale_cached\":" << xs->Integral(&state);
        std::ofstream clear(cache_file+".clear");
        clear << "<genie_xsec_spline_list version=\"3.00\" uselog=\"0\"></genie_xsec_spline_list>";
        clear.close();
        cache->LoadFromXml(cache_file+".clear");
        if (cache->SplineExists(xs,&cloned)) throw std::runtime_error("Native cache did not clear");
        out << ",\"rebuilt_fresh_owner\":" << xs->Integral(&state);
        cache->CreateSpline(xs,&cloned,5,.8*energy,1.2*energy);
        if (!cache->SplineExists(xs,&cloned)) throw std::runtime_error("Native spline reconstruction failed");
        cache->SaveAsXml(cache_file+".after",false);
        out << ",\"rebuilt_cached\":" << xs->Integral(&state)
            << ",\"changed_registry\":";
        registry(out,xs->GetConfig());
      } else if (mode=="cache") {
        if (!valid||!open||cache_file.empty()||coh||row!=0)
          throw std::runtime_error("Cache requires one valid open electron or PhotonRES row");
        // Build the exact native lookup key from the same target rewrite.
        Interaction cloned(state);
        cloned.InitStatePtr()->TgtPtr()->SetId(hit==2112?kPdgTgtFreeN:kPdgTgtFreeP);
        const auto key=cache->BuildSplineKey(xs,&cloned);
        std::ofstream xml(cache_file);
        xml << std::setprecision(17)
            << "<genie_xsec_spline_list version=\"3.00\" uselog=\"0\"><genie_tune name=\""
            << kTune << "\"><spline nknots=\"5\" name=\"" << escape_xml(key) << "\">";
        for (double k:{.5,.75,1.,1.25,1.5})
          xml << "<knot><E>"<<k*energy<<"</E><xsec>2.5e-8</xsec></knot>";
        xml << "</spline></genie_tune></genie_xsec_spline_list>";
        xml.close();
        cache->LoadFromXml(cache_file);
        if (!cache->SplineExists(xs,&cloned)) throw std::runtime_error("Expected cache key absent");
        out << ",\"lookup_key\":" << quote(key) << ",\"cloned_free\":"
            << (cloned.TestBit(electron?kIAssumeFreeElectron:kIAssumeFreeNucleon)?"true":"false")
            << ",\"spline_value\":" << cache->GetSpline(xs,&cloned)->Evaluate(energy)
            << ",\"owner_cached\":" << xs->Integral(&state);
        if (glres||res) {
          // Resolve the same named algorithm with a changed XML numeric value.
          // Native ID is unchanged and the old spline still serves the call.
          auto changed=alg->GetConfig();
          set_registry(&changed,"Xsec-Wmin",.123);
          const_cast<XSecAlgorithmI*>(xs)->Configure(changed);
          out << ",\"changed_registry\":";
          registry(out,xs->GetConfig());
          out << ",\"cache_survives_changed_XML\":" << (cache->SplineExists(xs,&cloned)?"true":"false")
              << ",\"changed_owner_cached\":" << xs->Integral(&state);
        }
      } else {
        const double owner=xs->Integral(&state);
        out << ",\"owner\":"; number(out,owner);
        out << ",\"owner_numeric\":" << quote(number_status(owner));
        if (valid&&open) {
          Interaction cloned(state);
          cloned.SetBit(kISkipProcessChk);
          const auto& config=integration->GetConfig();
          const auto method=utils::gsl::IntegrationNDimTypeFromString(config.GetString("gsl-integration-type"));
          const auto maxeval=config.GetInt("gsl-max-eval");
          const double scale=1e-38*units::cm2;
          int calls=0,nonfinite=0,negative=0;
          ROOT::Math::Functor fn([&](const double* node){
            ++calls;
            cloned.KinePtr()->SetKV(kKVn1,node[0]);
            cloned.KinePtr()->SetKV(kKVn2,node[1]);
            if (coh) cloned.KinePtr()->SetKV(kKVn3,node[2]);
            const double value=xs->XSec(&cloned,chart);
            if (!std::isfinite(value)) ++nonfinite;
            if (value<0) ++negative;
            return value/scale;
          },coh?3:2);
          const double low[3]={-1,0,0},high[3]={1,1,1};
          ROOT::Math::IntegratorMultiDim replay(fn,method,0,0,maxeval);
          const double integrated=replay.Integral(low,high)*scale;
          out << ",\"replay\":"; number(out,integrated);
          out << ",\"replay_error\":"; number(out,replay.Error()*scale);
          out << ",\"replay_status\":" << replay.Status()
              << ",\"replay_root_neval\":" << replay.GetIntegrator()->NEval()
              << ",\"replay_count\":" << calls << ",\"replay_nonfinite\":" << nonfinite
              << ",\"replay_negative\":" << negative
              << ",\"replay_free_bit\":"
              << (cloned.TestBit(electron?kIAssumeFreeElectron:kIAssumeFreeNucleon)?"true":"false");
        }
      }
    }
    out << "}\n";
    out.flush();
    if (++row%100==0||mode!="points")
      std::cout << model << ' ' << mode << " completed row " << row << std::endl;
  }
  if (aggregate) flush_chunk();
  if (!input.eof()||!out) throw std::runtime_error("Incomplete input/output");
  std::cout << model << ' ' << mode << " complete " << row << std::endl;
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 2;
}
