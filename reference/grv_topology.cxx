// Export numerical connectivity only. No PDF coefficients are redistributed.
#include <TGraph2D.h>
#include <TGraphDelaunay2D.h>
#include <TROOT.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
int main(int argc,char**argv)try{
 if(argc!=3)throw std::runtime_error("usage: grv_topology GRID OUTPUT");
 if(std::ifstream(argv[2]).good())throw std::runtime_error("Output exists");
 std::ifstream in(argv[1]);std::string s;for(int i=0;i<21;++i)std::getline(in,s);
 double x[68],q[27];for(double&v:x)in>>v;for(double&v:q)in>>v;
 if(!in)throw std::runtime_error("Invalid grid");
 TGraph2D graph(68*27);graph.SetDirectory(nullptr);
 for(int j=0;j<27;++j)for(int i=0;i<68;++i)graph.SetPoint(j*68+i,std::log(x[i]),std::log(q[j]),0.);
 TGraphDelaunay2D tri(&graph);tri.FindAllTriangles();
 int diagonal[67][26],counts[67][26]={};for(auto&row:diagonal)for(int&v:row)v=-1;
 for(const auto&t:tri){int xi[3],qj[3];for(int k=0;k<3;++k){xi[k]=t.idx[k]%68;qj[k]=t.idx[k]/68;}
  int i=*std::min_element(xi,xi+3),j=*std::min_element(qj,qj+3);
  if(i>=67||j>=26||*std::max_element(xi,xi+3)!=i+1||*std::max_element(qj,qj+3)!=j+1)throw std::runtime_error("Nonrectangular triangulation");
  bool ll=false,ur=false;for(int k=0;k<3;++k){ll|=(xi[k]==i&&qj[k]==j);ur|=(xi[k]==i+1&&qj[k]==j+1);}
  int d=ll&&ur?1:0;
  if(diagonal[i][j]!=-1&&diagonal[i][j]!=d)throw std::runtime_error("Inconsistent diagonal");
  diagonal[i][j]=d;++counts[i][j];
 }
 std::ofstream out(argv[2]);out<<"{\"root_version\":\""<<gROOT->GetVersion()<<"\",\"triangles\":"<<tri.GetNdt()<<",\"diagonals\":[";
 for(int i=0;i<67;++i){if(i)out<<',';out<<'[';for(int j=0;j<26;++j){if(counts[i][j]!=2)throw std::runtime_error("Missing triangles");if(j)out<<',';out<<diagonal[i][j];}out<<']';}out<<"]}\n";
 return out?0:2;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
