// Development-only observer of the separately installed LHAPDF library.
#include <LHAPDF/LHAPDF.h>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>

int main(int argc, char **argv) {
  if (argc != 3) return 2;
  LHAPDF::setVerbosity(0);
  std::unique_ptr<LHAPDF::PDF> pdf(LHAPDF::mkPDF(argv[1], std::stoi(argv[2])));
  std::cout << std::setprecision(17);
  std::cout << "{\"version\":\"" << LHAPDF::version() << "\",\"x_min\":" << pdf->xMin()
            << ",\"x_max\":" << pdf->xMax() << ",\"q2_min\":" << pdf->q2Min()
            << ",\"q2_max\":" << pdf->q2Max() << ",\"force_positive\":" << pdf->forcePositive()
            << ",\"interpolator\":\"" << pdf->info().get_entry("Interpolator")
            << "\",\"extrapolator\":\"" << pdf->info().get_entry("Extrapolator") << "\"}\n";
  double x, q2;
  int flavor;
  unsigned long count = 0;
  while (std::cin >> x >> q2 >> flavor) {
    std::cout << "[" << x << "," << q2 << "," << flavor << "," << pdf->xfxQ2(flavor, x, q2) << "]\n";
    if (++count % 10000 == 0) std::cerr << "LHAPDF observer completed " << count << " points\n";
  }
  return std::cin.eof() ? 0 : 3;
}
