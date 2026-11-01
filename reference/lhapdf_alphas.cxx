// Development-only observer of the installed LHAPDF AlphaS model.
#include <LHAPDF/LHAPDF.h>
#include <iomanip>
#include <iostream>
#include <memory>
int main(int argc, char **argv) {
  if (argc != 3) return 2;
  LHAPDF::setVerbosity(0);
  std::unique_ptr<LHAPDF::PDF> pdf(LHAPDF::mkPDF(argv[1], std::stoi(argv[2])));
  std::cout << std::setprecision(17);
  std::cout << "{\"version\":\"" << LHAPDF::version()
            << "\",\"alpha_type\":\"" << pdf->info().get_entry("AlphaS_Type") << "\"}\n";
  double q2;
  while (std::cin >> q2) std::cout << "[" << q2 << "," << pdf->alphasQ2(q2) << "]\n";
  return std::cin.eof() ? 0 : 3;
}
