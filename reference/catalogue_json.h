// JSON serialization for the development-only registry exporter.
#pragma once
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include "Framework/Registry/Registry.h"
using namespace genie;
std::string quote(const std::string &s) {
  std::ostringstream o; o << '"';
  for (unsigned char c:s) {
    if(c=='"' || c=='\\') o << '\\' << c;
    else if(c<32) o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
    else o << c;
  }
  o << '"'; return o.str();
}
void registry(std::ostream &o, const Registry &r) {
  o << '{'; bool first=true;
  for (const auto &kv:r.GetItemMap()) {
    if(!first)o << ','; first=false;
    const auto &k=kv.first; auto t=r.ItemType(k);
    o << quote(k) << ":{\"type\":" << quote(RgType::AsString(t)) << ",\"value\":";
    switch(t) {
      case kRgBool:o << (r.GetBool(k)?"true":"false");break;
      case kRgInt:o << r.GetInt(k);break;
      case kRgDbl:if(!std::isfinite(r.GetDouble(k)))throw std::runtime_error("Nonfinite registry value");o << r.GetDouble(k);break;
      case kRgStr:o << quote(r.GetString(k));break;
      case kRgAlg:{auto a=r.GetAlg(k);o << "{\"name\":" << quote(a.name) << ",\"config\":" << quote(a.config) << '}';break;}
      default:o << "null,\"export_status\":\"opaque_ROOT_object\"";
    }
    o << '}';
  }
  o << '}';
}
