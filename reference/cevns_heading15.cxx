// Independent local oracle for Patton CEvNS heading 15. No cross section formula is copied.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <Math/Functor.h>
#include <Math/Integrator.h>
#include <TLorentzVector.h>
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Conventions/Units.h"
#include "Framework/EventGen/GEVGDriver.h"
#include "Framework/EventGen/EventGeneratorI.h"
#include "Framework/EventGen/InteractionList.h"
#include "Framework/Messenger/Messenger.h"
#include "Framework/Interaction/Interaction.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
#include "Physics/Coherent/XSection/NuclDensityMomentIntegrand.h"
#include "Physics/Coherent/XSection/PattonCEvNSPXSec.h"
#include "Physics/NuclearState/NuclearUtils.h"

using namespace genie;
using std::string;
using Model = XSecAlgorithmI;

const char* truth(bool value) { return value ? "true" : "false"; }
string name(const Algorithm& algorithm) { return algorithm.Id().Name()+"/"+algorithm.Id().Config(); }

void configure(const string& tune, const string& list) {
    auto* run = RunOpt::Instance();
    run->SetTuneName(tune);
    run->SetEventGeneratorList(list);
    run->EnableBareXSecPreCalc(false);
    run->BuildTune();
    Messenger::Instance()->SetPriorityLevel("CEvNS",log4cpp::Priority::WARN);
    Messenger::Instance()->SetPriorityLevel("Nuclear",log4cpp::Priority::WARN);
}

void moments(std::ostream& out, int a, double upper, bool tight) {
    out << "[";
    for (int k=0; k<=6; k+=2) {
        utils::gsl::wrap::NuclDensityMomentIntegrand f(a,k);
        ROOT::Math::Integrator ig(f, ROOT::Math::IntegrationOneDim::kADAPTIVE,
                                  tight ? 1e-12 : 1., tight ? 1e-10 : 1e-3, 10000);
        const double result = ig.Integral(0, upper*utils::nuclear::Radius(a));
        if (k) out << ',';
        out << "{\"value\":" << 2*constants::kPi*result << ",\"error\":" << ig.Error()
            << ",\"status\":" << ig.Status() << ",\"evals\":" << ig.NEval() << "}";
    }
    out << ']';
}

double project(const Model& model, Interaction& state, double lo, double hi) {
    if (hi<=lo) return 0.;
    auto point = [&](double q) {
        state.KinePtr()->SetQ2(q);
        return model.XSec(&state,kPSQ2fE);
    };
    if (point(lo)==0.) return 0.;
    // Locate the first positive-to-zero transition inside the physical total
    // domain. The exact model is called on every bracketing query.
    if (point(hi)==0.) {
        double a=lo,b=hi;
        for (int i=0;i<60;++i) {
            double middle=(a+b)/2.;
            if (point(middle)>0.) a=middle;
            else b=middle;
        }
        hi=a;
    }
    ROOT::Math::Functor1D fun(point);
    ROOT::Math::Integrator ig(fun, ROOT::Math::IntegrationOneDim::kADAPTIVE,1e-38,1e-11,10000);
    const double value=ig.Integral(lo,hi);
    if (!std::isfinite(value) || ig.Status()!=0) throw std::runtime_error("Independent projection failed");
    return value;
}

void direct(std::istream& in, std::ostream& out, bool tight, double upper, double theta) {
    configure("GVLE18_01a_00_000", "CEvNS");
    auto* fac=AlgFactory::Instance();
    auto* base=fac->GetAlgorithm("genie::PattonCEvNSPXSec","Default");
    PattonCEvNSPXSec model;
    Registry cfg(base->GetConfig());
    cfg.UnLock(); cfg.InhibitItemLocks();
    cfg.Set("nuclear-density-moment-gsl-upper-limit",upper);
    cfg.Set("WeinbergAngle",theta);
    if(tight) {
        cfg.Set("nuclear-density-moment-gsl-rel-tol",1e-10);
        cfg.Set("nuclear-density-moment-gsl-abs-tol",1e-12);
    }
    cfg.RestoreItemLocks(); cfg.Lock(); model.Configure(cfg);
    int pdg,probe,flags;
    double energy,q,bin_lo,bin_hi;
    unsigned count=0;
    while(in>>pdg>>probe>>energy>>q>>bin_lo>>bin_hi>>flags) {
        std::unique_ptr<Interaction> state(Interaction::CEvNS(pdg,probe,energy));
        const Target& target=state->InitState().Tgt();
        state->KinePtr()->SetQ2(q);
        out<<"{\"pdg\":"<<pdg<<",\"probe\":"<<probe<<",\"energy\":"<<energy
           <<",\"q2\":"<<q<<",\"A\":"<<target.A()<<",\"Z\":"<<target.Z()
           <<",\"nucleus\":"<<truth(target.IsNucleus())<<",\"process\":"<<truth(model.ValidProcess(state.get()))
           <<",\"kinematics\":"<<truth(model.ValidKinematics(state.get()));
        if(target.IsNucleus()) {
            const double mass=PDGLibrary::Instance()->Find(pdg)->Mass();
            out<<",\"mass\":"<<mass<<",\"dq2\":"<<model.XSec(state.get(),kPSQ2fE)
               <<",\"dta\":"<<model.XSec(state.get(),kPSTAfE);
            if(flags&1) {
                out<<",\"moments\":";
                moments(out,target.A(),upper,tight);
            }
            const auto limits=state->PhaseSpace().Q2Lim();
            if(flags&2) {
                const bool safe=limits.min>0 && limits.max>limits.min;
                out<<",\"owning_domain\":"<<truth(safe)<<",\"qlo\":"<<limits.min<<",\"qhi\":"<<limits.max;
                if(safe) {
                    out<<",\"owning\":"<<model.Integral(state.get());
                    // Separate numerator tolerance from loose native stopping.
                    if(flags&4) out<<",\"projection\":"<<project(model,*state,limits.min,limits.max);
                    if(flags&8) out<<",\"projection_bin\":"
                                    <<project(model,*state,std::max(limits.min,bin_lo),std::min(limits.max,bin_hi));
                }
            }
        }
        out<<"}\n";
        if(++count%32==0) {out.flush();std::cout<<"Native direct rows "<<count<<std::endl;}
    }
    if(!in.eof()) throw std::runtime_error("Malformed direct input");
    std::cout<<"Native direct rows "<<count<<std::endl;
}

void dispatch(std::istream& in, std::ostream& out, const string& list) {
    const string tune="GVLE18_01a_00_000";
    configure(tune,list);
    int target, probe;
    double energy,q;
    unsigned count=0;
    while(in>>target>>probe>>energy>>q) {
        InitialState init(target,probe);
        init.SetProbeP4(TLorentzVector(0,0,energy,energy));
        GEVGDriver driver;
        driver.SetEventGeneratorList(list);
        driver.Configure(init);
        const auto* interactions=driver.Interactions();
        bool first=true;
        out<<"{\"tune\":\""<<tune<<"\",\"list\":\""<<list<<"\",\"target\":"<<target
           <<",\"probe\":"<<probe<<",\"energy\":"<<energy<<",\"q2\":"<<q<<",\"channels\":[";
        if(interactions) for(const auto* item:*interactions) {
            const auto* gen=driver.FindGenerator(item);
            if(!gen || !gen->CrossSectionAlg()) throw std::runtime_error("Incomplete actual generator root");
            const auto* xs=gen->CrossSectionAlg();
            if(!first) out<<',';
            first=false;
            bool coherent=item->ProcInfo().IsCoherentElastic();
            out<<"{\"generator\":\""<<name(*gen)<<"\",\"algorithm\":\""<<name(*xs)
               <<"\",\"coherent_elastic\":"<<truth(coherent)<<",\"weak_nc\":"<<truth(item->ProcInfo().IsWeakNC())
               <<",\"valid_process\":"<<truth(xs->ValidProcess(item));
            if(coherent) {
                const auto* intg=xs->SubAlg("XSec-Integrator");
                if(!intg) throw std::runtime_error("Unresolved coherent elastic integrator");
                Interaction state(*item);
                state.KinePtr()->SetQ2(q);
                out<<",\"integrator\":\""<<name(*intg)<<"\",\"hit\":"<<state.InitState().Tgt().HitNucPdg()
                   <<",\"dq2\":"<<xs->XSec(&state,kPSQ2fE)<<",\"dta\":"<<xs->XSec(&state,kPSTAfE)
                   <<",\"owning\":"<<xs->Integral(&state);
            }
            out<<'}';
        }
        out<<"]}\n";out.flush();
        std::cout<<"Actual "<<list<<" root row "<<++count<<" target="<<target<<" probe="<<probe<<std::endl;
    }
    if(!in.eof()) throw std::runtime_error("Malformed dispatch input");
}

int main(int argc,char** argv) try {
    if(argc<5 || std::ifstream(argv[3]).good()) throw std::runtime_error(
        "cevns_heading15 direct|dispatch INPUT OUTPUT tight|default [upper theta] | CEvNS|Default");
    std::ifstream in(argv[2]);
    std::ofstream out(argv[3]);
    if(!in || !out) throw std::runtime_error("Reference I/O failed");
    out<<std::setprecision(17);
    const string mode=argv[1], profile=argv[4];
    if(mode=="direct" && argc==7 && (profile=="tight" || profile=="default"))
        direct(in,out,profile=="tight",std::stod(argv[5]),std::stod(argv[6]));
    else if(mode=="dispatch" && argc==5 && (profile=="CEvNS" || profile=="Default")) dispatch(in,out,profile);
    else throw std::runtime_error("Unknown mode or profile");
    out.flush();
    if(!out) throw std::runtime_error("Output failure");
    std::_Exit(0);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 2;
}
