// Keep the original v1 observer immutable for its sealed service receipts.
// Native factory singleton teardown can fault after a complete readout; the
// runtime-inventory observer likewise uses _exit after flushing each child.
#define main xml_catalogue_observer_main
#include "xml_catalogue_probe.cxx"
#undef main
#include <cstdlib>
int main(int argc,char** argv) {
  const int result=xml_catalogue_observer_main(argc,argv);
  std::cout.flush();std::cerr.flush();std::_Exit(result);
}
