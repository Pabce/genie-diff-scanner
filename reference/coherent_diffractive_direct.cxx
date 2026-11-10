// Read-only witnesses for direct currents outside the generated interaction lists.
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "TDatabasePDG.h"
#include "THashList.h"
#include "TParticlePDG.h"
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Conventions/Constants.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/KineUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

using namespace genie;
void finite(std::ostream& out, double value) {
  if (std::isfinite(value)) out << value;
  else out << "null";
}

int main(int argc, char** argv) try {
  if (argc != 4 || std::ifstream(argv[2]).good() || std::ifstream(argv[3]).good())
    throw std::runtime_error("coherent_diffractive_direct REQUEST NEW_OUTPUT NEW_MASSES");
  auto* run = RunOpt::Instance();
  run->SetTuneName("G21_11a_00_000");
  run->SetEventGeneratorList("COHPION");
  run->EnableBareXSecPreCalc(false);
  run->BuildTune();
  auto* pdg = PDGLibrary::Instance();
  TIter particles(pdg->DBase()->ParticleList());
  std::map<int,double> masses;
  while (auto* entry=particles()) {
    const auto* particle=dynamic_cast<const TParticlePDG*>(entry);
    if (particle && std::isfinite(particle->Mass()) && particle->Mass()>=0.)
      masses[particle->PdgCode()]=particle->Mass();
  }
  std::ofstream mass_out(argv[3]);
  mass_out << std::setprecision(17)
           << "{\"native_commit\":\"b230cbdd6b35bedcd0725cd0962a9ff57d58d695\",\"masses\":{";
  bool first=true;
  for (auto [code,mass]:masses) {
    if (!first) mass_out << ',';
    first=false;
    mass_out << '\n' << quote(std::to_string(code)) << ':' << mass;
  }
  mass_out << "\n}}\n";
  mass_out.close();
  if (!mass_out) throw std::runtime_error("Could not write native PDG masses");

  std::ifstream in(argv[1]);
  std::ofstream out(argv[2]);
  out << std::setprecision(17) << "{\"pdg_rows\":" << masses.size()
      << ",\"em_q2_min\":" << KPhaseSpace::GetQ2MinEM()
      << ",\"resolved_xml\":{";
  first=true;
  for (const auto* name:{"CommonParam.xml","ModelConfiguration.xml","master_config.xml",
                        "ReinDFRPXSec.xml","ReinSehgalCOHPiPXSec.xml",
                        "BergerSehgalCOHPiPXSec2015.xml","BergerSehgalFMCOHPiPXSec2015.xml",
                        "AlvarezRusoCOHPiPXSec.xml"}) {
    if (!first) out << ',';
    first=false;
    out << quote(name) << ':' << quote(utils::xml::GetXMLFilePath(name));
  }
  out << "},\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t i=0;i<_dyld_image_count();++i){
    if(i) out << ',';
    out << quote(_dyld_get_image_name(i));
  }
#endif
  out << "]}\n";

  std::string family, current;
  int probe;
  double energy, x, y, t;
  int count=0;
  std::vector<std::unique_ptr<Interaction>> states;
  while (in >> family >> current >> probe >> energy >> x >> y >> t) {
    const bool dfr=family=="ReinDFRPXSec";
    const std::map<std::string,InteractionType_t> currents={
      {"NC",kIntWeakNC},{"WeakMix",kIntWeakMix},{"EM",kIntEM},
      {"DarkMatter",kIntDarkMatter},{"DarkNC",kIntDarkNC}};
    const auto type=currents.at(current);
    auto* algorithm=AlgFactory::Instance()->GetAlgorithm("genie::"+family,"Default");
    auto* model=dynamic_cast<const XSecAlgorithmI*>(algorithm);
    if(!model) throw std::runtime_error("Missing native model");
    if(!masses.count(probe)) throw std::runtime_error("Witness probe unavailable");
    std::unique_ptr<Interaction> state(dfr ? Interaction::DFRCC(1000010010,2212,probe,energy)
                                           : Interaction::COHNC(1000060120,probe,111,energy));
    state->SetProcInfo(ProcessInfo(dfr ? kScDiffractive : kScCoherentProduction,type));
    // Rebuild a stationary-target beam with finite on-shell incoming momentum.
    const double beam_mass=masses.at(probe);
    TLorentzVector beam(0.,0.,std::sqrt(energy*energy-beam_mass*beam_mass),energy);
    state->InitStatePtr()->SetProbeP4(beam);
    state->KinePtr()->Setx(x);
    state->KinePtr()->Sety(y);
    state->KinePtr()->Sett(t);
    if(dfr) utils::kinematics::UpdateWQ2FromXY(state.get());
    else {
      const double mass=family=="AlvarezRusoCOHPiPXSec" ? constants::kNucleonMass : masses.at(1000060120);
      state->KinePtr()->SetQ2(2*mass*energy*x*y);
    }
    const auto measure=dfr ? kPSxytfE : family=="ReinSehgalCOHPiPXSec" ? kPSxyfE
                       : family=="AlvarezRusoCOHPiPXSec" ? kPSElOlOpifE : kPSQ2yfE;
    auto* lepton=state->FSPrimLepton();
    const auto q2=state->Kine().Q2();
    if(family=="AlvarezRusoCOHPiPXSec"){
      const double el=energy*(1-y), nu=energy*y;
      const double cosine=1-q2/(2*energy*el), sine=std::sqrt(std::max(0.,1-cosine*cosine));
      const double p=std::sqrt(std::max(0.,nu*nu-constants::kPi0Mass*constants::kPi0Mass));
      state->KinePtr()->SetFSLeptonP4(TLorentzVector(el*sine,0.,el*cosine,el));
      state->KinePtr()->SetHadSystP4(TLorentzVector(p*std::sin(t),0.,p*std::cos(t),nu));
    }
    const bool valid=lepton && model->ValidProcess(state.get()) && model->ValidKinematics(state.get());
    const double value=lepton ? model->XSec(state.get(),measure) : NAN;
    out << "{\"family\":" << quote(family) << ",\"current\":" << quote(current)
        << ",\"probe\":" << probe << ",\"energy\":" << energy << ",\"x\":" << x
        << ",\"y\":" << y << ",\"t\":" << t << ",\"q2\":" << q2
        << ",\"valid\":" << (valid ? "true" : "false")
        << ",\"fs_pdg\":" << state->FSPrimLeptonPdg() << ",\"fs_mass\":";
    finite(out,lepton ? lepton->Mass() : NAN);
    out << ",\"value\":";
    finite(out,value);
    out << "}\n";
    out.flush();
    states.push_back(std::move(state));
    std::cout << "Direct current witness " << ++count << ' ' << family << ' ' << current << '\n' << std::flush;
  }
  if (!in.eof() || !out) throw std::runtime_error("Incomplete direct-current readback");
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 2;
}
