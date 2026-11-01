// Development-only stationary profile of the unchanged native angular oracle.
// The linked native point density and adaptive two-angle integration remain
// independent of the new pure one-dimensional stationary reduction.
#define main stationary_original_angular_entry
#include "nuclear_qel_angular_integral.cxx"
#undef main

int main(int argc,char**argv)try {
 if(argc<5)throw std::runtime_error("nuclear_qel_stationary INPUT OUTPUT DO_PAULI RELTOL [XML_KEY=DOUBLE ...]");
 std::ifstream input(argv[1]);if(!input)throw std::runtime_error("Missing stationary input");
 int probe,a,z;double energy,px,py,pz,removal,radius,cosine,phi;std::string mode;size_t rows=0;
 while(input>>probe>>a>>z>>energy>>px>>py>>pz>>removal>>radius>>cosine>>phi>>mode){
  if(px!=0||py!=0||pz!=0)throw std::runtime_error("Stationary observer requires exactly zero spatial momentum");
  if(!std::isfinite(energy)||energy<=0||!std::isfinite(removal)||!std::isfinite(radius)||radius<0)
   throw std::runtime_error("Malformed stationary state");
  if(mode!="OnShell"&&mode!="UseNuclearModel"&&mode!="UseGroundStateRemnant"&&mode!="ValenciaStyleQValue")
   throw std::runtime_error("Unsupported binding mode");
  ++rows;
 }
 if(!input.eof()||!rows)throw std::runtime_error("Malformed or empty stationary input");
 return stationary_original_angular_entry(argc,argv);
}catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 2;}
