// Synthetic total-graph fixture only; no events or native model generation.
#include <fstream>
#include <vector>
#include <TFile.h>
#include <TGraph.h>
#include <TROOT.h>
#include "catalogue_json.h"
#include "Framework/ParticleData/PDGLibrary.h"
#include "Framework/Utils/RunOpt.h"
int main(int argc,char**argv)try{
 if(argc!=3||std::ifstream(argv[1]).good()||std::ifstream(argv[2]).good())throw std::runtime_error("event_library_fixture NEW_ROOT NEW_JSONL");
 auto*run=genie::RunOpt::Instance();run->SetTuneName("EX00_00a_00_000");run->SetEventGeneratorList("Default");run->EnableBareXSecPreCalc(false);run->BuildTune();auto*pdg=genie::PDGLibrary::Instance();
 struct Record{int target,probe;std::string current,path;};std::vector<Record> records;
 {
  TFile file(argv[1],"CREATE");if(file.IsZombie())throw std::runtime_error("Cannot create fixture");
  for(int target:{1000060120,1000180400})for(std::string current:{"CC","NC"})for(int probe:{12,-12,14,-14,16,-16}){
   if(current=="NC"&&std::abs(probe)!=14)continue;
   if(target==1000180400&&current=="CC"&&probe==-16)continue; // Explicit missing-graph diagnostic.
   auto*t=pdg->Find(target);auto*p=pdg->Find(probe);if(!t||!p)throw std::runtime_error("PDG fixture unavailable");
   std::vector<double>x={.1,.5,1.,2.,4.},y={0.,.4,1.2,2.3,4.};bool sorted=true;
   if(current=="CC"&&probe==-12){x={1.,5.,2.,4.};y={1.,25.,4.,16.};sorted=false;}
   if(current=="CC"&&probe==14)sorted=false;
   if(current=="CC"&&probe==-14){x={.5,.5,1.5,3.};y={.2,.6,1.8,4.};sorted=false;}
   if(current=="CC"&&probe==16){x.clear();y.clear();sorted=false;}
   if(current=="CC"&&probe==-16){x={1.};y={.6};sorted=false;}
   const double scale=(target==1000060120?1.:1.7)*(probe>0?1.:.65);for(double&v:y)v*=scale;
   std::string target_name=t->GetName(),current_name=current=="CC"?"cc":"nc",probe_name=current=="CC"?p->GetName():(probe>0?"nu":"nu_bar");
   auto*td=file.GetDirectory(target_name.c_str());if(!td)td=file.mkdir(target_name.c_str());auto*cd=td->GetDirectory(current_name.c_str());if(!cd)cd=td->mkdir(current_name.c_str());auto*nd=cd->mkdir(probe_name.c_str());if(!nd)throw std::runtime_error("Duplicate native graph path");nd->cd();TGraph g(x.size(),x.data(),y.data());g.SetName("xsec");if(sorted)g.SetBit(TGraph::kIsSortedX);g.Write();records.push_back({target,probe,current,target_name+"/"+current_name+"/"+probe_name+"/xsec"});file.cd();
  }
  file.Write();file.Close();
 }
 TFile file(argv[1],"READ");std::ofstream out(argv[2]);if(file.IsZombie()||!out)throw std::runtime_error("Readback failure");out<<std::setprecision(17)<<"{\"root_version\":"<<quote(gROOT->GetVersion())<<",\"synthetic_fixture\":true}\n";
 for(const auto&r:records){auto*g=dynamic_cast<TGraph*>(file.Get(r.path.c_str()));if(!g)throw std::runtime_error("Graph readback missing");out<<"{\"target_pdg\":"<<r.target<<",\"probe_pdg\":"<<r.probe<<",\"current\":"<<quote(r.current)<<",\"sorted_x\":"<<(g->TestBit(TGraph::kIsSortedX)?"true":"false")<<",\"x\":[";for(int i=0;i<g->GetN();++i){if(i)out<<',';out<<g->GetPointX(i);}out<<"],\"y\":[";for(int i=0;i<g->GetN();++i){if(i)out<<',';out<<g->GetPointY(i);}out<<"]}\n";}
 out.flush();if(!out)throw std::runtime_error("Write failure");std::cout<<"Synthetic event-library graphs exported "<<records.size()<<'\n';return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
