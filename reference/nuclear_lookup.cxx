// Independent ROOT uniform-axis bin lookup fixture, no copied bin algorithm.
#include <TAxis.h>
#include <TROOT.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
int main(int argc,char **argv)try{
 if(argc!=2||std::ifstream(argv[1]).good())throw std::runtime_error("nuclear_lookup NEW_OUTPUT");std::ofstream out(argv[1]);out<<std::setprecision(17)<<"{\"root_version\":\""<<gROOT->GetVersion()<<"\",\"axes\":[";bool first=true;
 for(double pmax:{.1005,1.,1.073,4.}){const int n=int(1000*pmax);TAxis axis(n,0.,pmax);if(!first)out<<',';first=false;out<<"{\"pmax\":"<<pmax<<",\"n\":"<<n<<",\"points\":[";bool f=true;
  auto row=[&](double p){if(!f)out<<',';f=false;out<<'['<<p<<','<<axis.FindBin(p)<<']';};row(-.1);row(0.);row(pmax);row(pmax+.1);
  const double width=pmax/n;for(int i=0;i<=n;++i){const double edge=width*i;row(std::nextafter(edge,-INFINITY));row(edge);row(std::nextafter(edge,INFINITY));row(pmax*i/n);row(pmax*(double(i)/n));}out<<"]}";
 }
 out<<"],\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<'"'<<_dyld_get_image_name(i)<<'"';}
#endif
 out<<"]}\n";return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
