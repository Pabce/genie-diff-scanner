// Observes a source-equivalent replay of the owning native integration path.
// Only the extra restored-bit replay changes the cloned Interaction.
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <TLorentzVector.h>
#include <Math/Integrator.h>
#include "catalogue_json.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Conventions/Controls.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/XSecAlgorithmI.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/Numerical/GSLUtils.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "Physics/XSectionIntegration/GSLXSecFunc.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

using namespace genie;

class CountedDensity : public ROOT::Math::IBaseFunctionOneDim {
public:
  CountedDensity(const XSecAlgorithmI& model, const Interaction& state, size_t& calls)
    : model_(model), state_(state), delegate_(&model, &state), calls_(calls) {}
  CountedDensity* Clone() const override { return new CountedDensity(model_, state_, calls_); }
private:
  double DoEval(double y) const override { ++calls_; return delegate_(y); }
  const XSecAlgorithmI& model_;
  const Interaction& state_;
  utils::gsl::dXSec_dy_E delegate_;
  size_t& calls_;
};

static void number(std::ostream& out, double value) {
  if(std::isfinite(value)) out << value;
  else out << "null";
}

static void replay(std::ostream& out, const XSecAlgorithmI& model, const Interaction& input,
                   const Registry& registry, const Range1D_t& limits, bool restore) {
  if(!model.ValidProcess(&input) || !input.PhaseSpace().IsAboveThreshold()) {
    out << "{\"ran\":false,\"value\":0,\"status\":null,\"error\":null,\"callbacks\":0,\"root_neval\":null}";
    return;
  }
  Interaction clone(input);
  clone.SetBit(kISkipProcessChk);
  if(restore && input.TestBit(kIAssumeFreeElectron)) clone.SetBit(kIAssumeFreeElectron);
  size_t calls = 0;
  CountedDensity density(model, clone, calls);
  const auto type = utils::gsl::Integration1DimTypeFromString(registry.GetString("gsl-integration-type"));
  ROOT::Math::Integrator integrator(density, type, 1.,
    registry.GetDouble("gsl-relative-tolerance"), registry.GetInt("gsl-max-eval"));
  const double scale = 1E-38 * units::cm2;
  const double value = integrator.Integral(limits.min, limits.max) * scale;
  out << "{\"ran\":true,\"value\":"; number(out, value);
  out << ",\"status\":" << integrator.Status() << ",\"error\":";
  number(out, integrator.Error() * scale);
  out << ",\"callbacks\":" << calls << ",\"root_neval\":" << integrator.NEval()
      << ",\"clone_free_bit\":" << (clone.TestBit(kIAssumeFreeElectron) ? "true" : "false") << '}';
}

int main(int argc, char** argv) try {
  if(argc != 8) throw std::runtime_error(
    "usage: leptonic_native_totals MODEL INPUT OUTPUT TUNE INTEGRATOR_TYPE RELTOL MAX_EVAL");
  const std::string name=argv[1];
  const bool nue = name=="NuElectronPXSec", annihilation = name=="IMDAnnihilationPXSec";
  if(!nue && !annihilation && name!="BardinIMDRadCorPXSec") throw std::runtime_error("Unknown model");
  if(std::ifstream(argv[3]).good()) throw std::runtime_error("Output exists");
  auto* run = RunOpt::Instance();
  run->SetTuneName(argv[4]);
  run->SetEventGeneratorList(nue ? "NuEElastic" : "IMD");
  run->EnableBareXSecPreCalc(false);
  run->BuildTune();

  const std::string integrator = nue ? "genie::NuElectronXSec" : "genie::IMDXSec";
  auto* config = AlgConfigPool::Instance()->FindRegistry(integrator, "Default");
  if(!config) throw std::runtime_error("Missing integrator registry");
  if(std::string(argv[5]) != "as-configured") {
    config->UnLock(); config->InhibitItemLocks();
    config->Set("gsl-integration-type", std::string(argv[5]));
    config->Set("gsl-relative-tolerance", std::stod(argv[6]));
    config->Set("gsl-max-eval", std::stoi(argv[7]));
    config->RestoreItemLocks(); config->Lock();
  }
  const auto* model = dynamic_cast<const XSecAlgorithmI*>(
    AlgFactory::Instance()->GetAlgorithm("genie::"+name, "Default"));
  if(!model) throw std::runtime_error("Missing model");
  const auto* owner = model->SubAlg("XSec-Integrator");
  if(!owner || owner->Id().Name()!=integrator) throw std::runtime_error("Unexpected owning integrator");
  const auto& resolved = owner->GetConfig();
  std::ifstream in(argv[2]);
  std::ofstream out(argv[3]);
  if(!in || !out) throw std::runtime_error("Open failed");
  out << std::setprecision(17);
  out << "{\"algorithm\":" << quote(model->Id().Name()) << ",\"configuration\":" << quote(model->Id().Config())
      << ",\"integrator\":" << quote(owner->Id().Name()) << ",\"integrator_configuration\":" << quote(owner->Id().Config())
      << ",\"registry\":";
  registry(out, resolved);
  out << ",\"xml_paths\":{";
  bool first = true;
  for(const auto& file : {name+".xml", std::string(nue ? "NuElectronXSec.xml" : "IMDXSec.xml"),
                          std::string("master_config.xml"),std::string("CommonParam.xml"),std::string("ModelConfiguration.xml")}) {
    if(!first) out << ',';
    first = false;
    out << quote(file) << ':' << quote(utils::xml::GetXMLFilePath(file));
  }
  out << "},\"loaded_images\":[";
#ifdef __APPLE__
  for(uint32_t i=0;i<_dyld_image_count();++i) {if(i) out << ','; out << quote(_dyld_get_image_name(i));}
#endif
  out << "]}\n";

  int target, probe, bit;
  double energy, y;
  size_t rows = 0;
  while(in >> target >> probe >> bit >> energy >> y) {
    if((bit!=0 && bit!=1) || !std::isfinite(energy) || energy<=0 || !std::isfinite(y))
      throw std::runtime_error("Malformed input");
    if((nue && std::abs(probe)!=12 && std::abs(probe)!=14 && std::abs(probe)!=16) ||
       (annihilation && probe!=-12) || (!nue && !annihilation && probe!=14))
      throw std::runtime_error("Nonphysical probe");
    InitialState init(target,probe);
    init.SetProbeP4(TLorentzVector(0,0,energy,energy));
    init.TgtPtr()->SetHitNucPdg(0);
    ProcessInfo proc(nue ? kScNuElectronElastic : annihilation ? kScIMDAnnihilation : kScInverseMuDecay,
      nue ? (std::abs(probe)==12 ? kIntWeakMix : kIntWeakNC) : kIntWeakCC);
    Interaction state(init,proc);
    state.KinePtr()->Sety(y);
    if(bit) state.SetBit(kIAssumeFreeElectron);
    Interaction clone(state);
    const auto& phase = state.PhaseSpace();
    const auto limits = phase.Limits(kKVy);
    const double owned = model->Integral(&state);
    out << "{\"target\":" << target << ",\"target_z\":" << state.InitState().Tgt().Z()
        << ",\"probe\":" << probe << ",\"energy\":" << energy << ",\"y\":" << y
        << ",\"input_free_bit\":" << (state.TestBit(kIAssumeFreeElectron) ? "true" : "false")
        << ",\"copy_free_bit\":" << (clone.TestBit(kIAssumeFreeElectron) ? "true" : "false")
        << ",\"above_threshold\":" << (phase.IsAboveThreshold() ? "true" : "false")
        << ",\"threshold\":" << phase.Threshold() << ",\"y_limits\":[" << limits.min << ',' << limits.max
        << "],\"native_point\":";
    number(out, model->XSec(&state, kPSyfE));
    out << ",\"owning_total\":"; number(out, owned);
    out << ",\"literal_replay\":"; replay(out,*model,state,resolved,limits,false);
    out << ",\"restored_replay\":"; replay(out,*model,state,resolved,limits,true);
    out << "}\n";
    if(++rows%8==0) { out.flush(); std::cout << "Native total replay rows " << rows << std::endl; }
  }
  if(!in.eof() || !out) throw std::runtime_error("Incomplete input/output");
  std::cout << "Native total replay complete " << rows << std::endl;
  return 0;
} catch(const std::exception& error) { std::cerr << error.what() << '\n'; return 2; }
