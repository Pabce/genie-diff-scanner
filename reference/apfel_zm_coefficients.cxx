// Development oracle for the separately built, unchanged APFEL3.1.1 routines.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mach-o/dyld.h>
extern "C" {
  double c2ns1a_(double*); double c2ns1b_(double*); double c2ns1c_(double*);
  double c2g1a_(double*); double clns1a_(double*); double clg1a_(double*);
  double c3ns1a_(double*); double c3ns1b_(double*); double c3ns1c_(double*);
}
int main() {
  std::cout << std::setprecision(17);
  std::cout << "{\"loaded_images\":[";
  for (unsigned i=0; i<_dyld_image_count(); ++i) {
    if(i) std::cout << ',';
    std::cout << std::quoted(_dyld_get_image_name(i));
  }
  std::cout << "]}\n";
  double x;
  while (std::cin >> x) {
    if (!(x>0 && x<1)) return 2;
    std::cout << '[' << c2ns1a_(&x) << ',' << c2ns1b_(&x) << ',' << c2ns1c_(&x)
      << ',' << c2g1a_(&x) << ',' << clns1a_(&x) << ',' << clg1a_(&x)
      << ',' << c3ns1a_(&x) << ',' << c3ns1b_(&x) << ',' << c3ns1c_(&x) << "]\n";
  }
  return std::cin.eof() ? 0 : 3;
}
