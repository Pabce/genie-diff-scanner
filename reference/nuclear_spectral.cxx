// Direct native SpectralFunc joint measure and numerical connectivity exporter.
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <TGraph2D.h>
#include <TGraphDelaunay2D.h>
#include <TROOT.h>
#include "Physics/NuclearState/NuclearModelI.h"
#define private public
#include "Physics/NuclearState/SpectralFunc.h"
#undef private
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Interaction/Target.h"
#include "catalogue_json.h"
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char **argv)try{
 using namespace genie;if(argc!=3)throw std::runtime_error("nuclear_spectral 12|56 OUTPUT");const int a=std::stoi(argv[1]);if(a!=12&&a!=56)throw std::runtime_error("Unsupported target");if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 unsetenv("GXMLPATH");RunOpt::Instance()->SetTuneName("G21_11a_00_000");RunOpt::Instance()->BuildTune();
 auto *model=dynamic_cast<const SpectralFunc*>(AlgFactory::Instance()->GetAlgorithm("genie::SpectralFunc","Default"));if(!model)throw std::runtime_error("Missing spectral model");Target target(a==12?6:26,a,2212);TGraph2D *graph=model->SelectSpectralFunction(target);if(!graph||graph->GetN()!=3200)throw std::runtime_error("Unexpected native asset grid");
 TGraphDelaunay2D triangles(graph);triangles.FindAllTriangles();int diagonals[39][79],counts[39][79]={};for(auto&row:diagonals)for(int&v:row)v=-1;
 std::array<double,6> moments{};const double nodes[3]={.5-std::sqrt(3./5.)/2,.5,.5+std::sqrt(3./5.)/2},weights[3]={5./18,4./9,5./18};
 for(const auto&t:triangles){
  int pi[3],wi[3];for(int k=0;k<3;++k){pi[k]=t.idx[k]/80;wi[k]=t.idx[k]%80;}
  const int i=*std::min_element(pi,pi+3),j=*std::min_element(wi,wi+3);
  if(i>=39||j>=79||*std::max_element(pi,pi+3)!=i+1||*std::max_element(wi,wi+3)!=j+1)throw std::runtime_error("Nonrectangular triangulation");
  bool ll=false,ur=false;for(int k=0;k<3;++k){ll|=pi[k]==i&&wi[k]==j;ur|=pi[k]==i+1&&wi[k]==j+1;}const int d=ll&&ur;
  if(diagonals[i][j]!=-1&&diagonals[i][j]!=d)throw std::runtime_error("Inconsistent connectivity");diagonals[i][j]=d;++counts[i][j];
  double x[3],y[3];for(int k=0;k<3;++k){x[k]=graph->GetX()[t.idx[k]];y[k]=graph->GetY()[t.idx[k]];}
  const double determinant=std::abs((x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]));
  for(int u=0;u<3;++u)for(int v=0;v<3;++v){const double p=x[0]+nodes[u]*(x[1]-x[0])+(1-nodes[u])*nodes[v]*(x[2]-x[0]),w=y[0]+nodes[u]*(y[1]-y[0])+(1-nodes[u])*nodes[v]*(y[2]-y[0]);const double weight=determinant*(1-nodes[u])*weights[u]*weights[v]*model->Prob(p,w,target);const std::array<double,6> value{1,p,w,p*p,w*w,p*w};for(int k=0;k<6;++k)moments[k]+=weight*value[k];}
 }
 std::ofstream out(argv[2]);out<<std::setprecision(17)<<"{\"registry\":";registry(out,model->GetConfig());out<<",\"root_version\":"<<quote(gROOT->GetVersion())<<",\"a\":"<<a<<",\"triangles\":"<<triangles.GetNdt()<<",\"diagonals\":[";
 for(int i=0;i<39;++i){if(i)out<<',';out<<'[';for(int j=0;j<79;++j){if(counts[i][j]!=2)throw std::runtime_error("Missing triangle");if(j)out<<',';out<<diagonals[i][j];}out<<']';}
 out<<"],\"raw_moments\":[";for(int k=0;k<6;++k){if(k)out<<',';out<<moments[k];}
 out<<"],\"envelope_ceiling\":"<<1.1*graph->GetZmax()<<",\"vertex_maximum\":"<<graph->GetZmax()<<",\"points\":[";bool first=true;
 auto row=[&](double p,double w){if(!first)out<<',';first=false;out<<'['<<p<<','<<w<<','<<model->Prob(p,w,target)<<']';};
 for(int i=0;i<39;++i)for(int j=0;j<79;++j)for(auto uv:{std::pair<double,double>{.23,.71},{.79,.31}}){double p=graph->GetX()[i*80]+uv.first*(graph->GetX()[(i+1)*80]-graph->GetX()[i*80]),w=graph->GetY()[j]+uv.second*(graph->GetY()[j+1]-graph->GetY()[j]);row(p,w);}
 for(double p:{graph->GetXmin()-.001,graph->GetXmin(),graph->GetXmax(),graph->GetXmax()+.001})for(double w:{graph->GetYmin()-.001,graph->GetYmin(),graph->GetYmax(),graph->GetYmax()+.001})row(p,w);
 out<<"],\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write error");std::cout<<"SpectralFunc A="<<a<<" native triangles="<<triangles.GetNdt()<<" normalization="<<moments[0]<<std::endl;std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
