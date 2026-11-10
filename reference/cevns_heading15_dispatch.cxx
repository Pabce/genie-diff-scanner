// Actual GVLE generator/list dispatch with explicit beam on the copied interaction.
#define main direct_entry
#define dispatch initial_dispatch
#include "cevns_heading15.cxx"
#undef main
#undef dispatch
#include "catalogue_json.h"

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
                state.InitStatePtr()->SetProbeP4(TLorentzVector(0,0,energy,energy));
                state.KinePtr()->SetQ2(q);
                out<<",\"integrator\":\""<<name(*intg)<<"\",\"hit\":"<<state.InitState().Tgt().HitNucPdg()
                   <<",\"dq2\":"<<xs->XSec(&state,kPSQ2fE)<<",\"dta\":"<<xs->XSec(&state,kPSTAfE)
                   <<",\"owning\":"<<xs->Integral(&state)
                   <<",\"registry\":";
                registry(out,xs->GetConfig());
                out<<",\"integrator_registry\":";
                registry(out,intg->GetConfig());
            }
            out<<'}';
        }
        out<<"]}\n";out.flush();
        std::cout<<"Actual "<<list<<" root row "<<++count<<" target="<<target<<" probe="<<probe<<std::endl;
    }
    if(!in.eof()) throw std::runtime_error("Malformed dispatch input");
}

int main(int argc,char** argv) try {
    if(argc!=4 || std::ifstream(argv[2]).good()) throw std::runtime_error(
        "cevns_heading15_dispatch INPUT OUTPUT CEvNS|Default");
    std::ifstream in(argv[1]);
    std::ofstream out(argv[2]);
    if(!in || !out) throw std::runtime_error("Dispatch I/O failed");
    const string list=argv[3];
    if(list!="CEvNS" && list!="Default") throw std::runtime_error("Unknown list");
    out<<std::setprecision(17);
    dispatch(in,out,list);
    out.flush();
    if(!out) throw std::runtime_error("Output failure");
    std::_Exit(0);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 2;
}
