// Read-only heading-2 observer. Uses the original native getters and services.
#include <fstream>
#include <iostream>
#include <type_traits>
#include "Framework/Algorithm/Algorithm.h"
#include "Framework/Algorithm/AlgFactory.h"
#include "Framework/Algorithm/AlgConfigPool.h"
#include "Framework/Utils/RunOpt.h"
#include "Framework/Utils/XmlParserUtils.h"
#include "catalogue_json.h"

struct OriginalGetter : genie::Algorithm {
  template<class T> static bool Read(const genie::Algorithm* a,const RgKey& k,T& v) {
    const auto f=&OriginalGetter::GetParam<T>;
    static_assert(std::is_same_v<std::remove_cv_t<decltype(f)>,bool (genie::Algorithm::*)(const RgKey&,T&,bool) const>);
    return (a->*f)(k,v,false);
  }
  // This fixture exercises the real Algorithm templates, not a reimplementation.
  OriginalGetter():Algorithm(){}
  using Algorithm::AddTopRegistry;
  using Algorithm::AddLowRegistry;
  using Algorithm::GetParam;
  using Algorithm::GetParamDef;
  using Algorithm::GetParamVect;
  using Algorithm::GetParamMat;
  using Algorithm::GetParamMatSym;
};
template<class T> void emit(std::ostream& o,const T& v){o<<v;}
template<> void emit(std::ostream& o,const std::string& v){o<<quote(v);}
template<> void emit(std::ostream& o,const bool& v){o<<(v?"true":"false");}
template<> void emit(std::ostream& o,const RgAlg& v){o<<"{\"name\":"<<quote(v.name)<<",\"config\":"<<quote(v.config)<<'}';}
template<class T> void query(std::ostream& o,const Algorithm* a,const std::string& key){
  T value{};bool found=OriginalGetter::Read(a,key,value);
  o<<"{\"found\":"<<(found?"true":"false")<<",\"value\":";
  if(found)emit(o,value);else o<<"null";o<<'}';
}
int main(int argc,char** argv) try {
  if(argc<4)throw std::runtime_error("usage: OUTPUT TUNE services|getter|fixture [ALGORITHM CONFIG QUERIES.tsv]");
  if(std::ifstream(argv[1]).good())throw std::runtime_error("Existing output preserved");
  std::string tune=argv[2],mode=argv[3];
  auto* run=RunOpt::Instance();run->SetTuneName(tune);run->SetEventGeneratorList("Default");
  run->EnableBareXSecPreCalc(false);run->BuildTune();
  auto* pool=AlgConfigPool::Instance();
  std::ofstream o(argv[1]);o<<std::setprecision(17)<<"{\"tune\":"<<quote(tune)<<",\"mode\":"<<quote(mode);
  if(mode=="services") {
    const std::vector<std::pair<std::string,std::string>> sets={
      {"Param","Diffractive"},{"Param","Kinematics"},{"PhaseSpaceCuts","Default"},
      {"Param","PDG"},{"HNL","ParameterSpace"},{"Dark","Masses"},{"Param","CKM"}};
    o<<",\"registries\":{";bool first=true;
    for(const auto& s:sets){
      auto* r=pool->CommonList(s.first,s.second);
      if(!first)o<<',';first=false;o<<quote("Common"+s.first+"List/"+s.second)<<':';
      if(r)registry(o,*r);else o<<"null";
    }
    o<<",\"GlobalParameterList/Default\":";registry(o,*pool->GlobalParameterList());o<<'}';
    o<<",\"xml\":{";first=true;
    for(const auto& file:{"CommonParam.xml","CommonPhaseSpaceCuts.xml","CommonHNL.xml","CommonDark.xml","FermiMomentumTables.xml"}){
      if(!first)o<<',';first=false;o<<quote(file)<<':'<<quote(utils::xml::GetXMLFilePath(file));
    }o<<'}';
  } else if(mode=="getter") {
    if(argc!=7)throw std::runtime_error("getter needs algorithm, config and queries");
    const Algorithm* a=AlgFactory::Instance()->GetAlgorithm(argv[4],argv[5]);
    if(!a)throw std::runtime_error("Native factory returned null");
    o<<",\"algorithm\":"<<quote(a->Id().Key())<<",\"registry\":";registry(o,a->GetConfig());
    o<<",\"queries\":{";std::ifstream in(argv[6]);if(!in)throw std::runtime_error("Missing queries");
    std::string type,key;bool first=true;
    while(in>>type>>key){
      if(!first)o<<',';first=false;o<<quote(key)<<':';
      if(type=="double")query<double>(o,a,key);
      else if(type=="int")query<int>(o,a,key);
      else if(type=="bool")query<bool>(o,a,key);
      else if(type=="string")query<std::string>(o,a,key);
      else if(type=="alg")query<RgAlg>(o,a,key);
      else throw std::runtime_error("Unknown query type");
    }o<<'}';
  } else if(mode=="fixture") {
    Registry high("high",false),low("low",false);
    high.Set("double",2.5);low.Set("double",9.);low.Set("int",7);low.Set("bool",true);
    low.Set("string",std::string("child-name"));low.Set("Ncoeffs",2);low.Set("coeff-0",3.);low.Set("coeff-1",4.);
    low.Set("Nrowmats",2);low.Set("Ncolmats",2);
    low.Set("mat-0-0",1.);low.Set("mat-0-1",2.);low.Set("mat-1-0",3.);low.Set("mat-1-1",4.);
    // GetDoubleDef writes a non-local default; GetParam must skip it.
    double d=high.GetDoubleDef("defaulted",13.);low.Set("defaulted",17.);
    OriginalGetter a;a.AddTopRegistry(&high,false);a.AddLowRegistry(&low,false);
    o<<",\"local_precedence\":";query<double>(o,&a,"double");
    o<<",\"precedence\":";query<double>(o,&a,"defaulted");
    o<<",\"inserted_default\":"<<d<<",\"default_is_local\":"<<(high.ItemIsLocal("defaulted")?"true":"false");
    double absent=0.;bool found=a.GetParamDef("absent",absent,23.);o<<",\"optional\":{\"found\":"<<(found?"true":"false")<<",\"value\":"<<absent<<'}';
    std::vector<double> vector;a.GetParamVect("coeff",vector);o<<",\"vector\":["<<vector[0]<<','<<vector[1]<<']';
    TMatrixT<double> matrix;a.GetParamMat("mat",matrix);o<<",\"matrix\":["<<matrix(0,0)<<','<<matrix(0,1)<<','<<matrix(1,0)<<','<<matrix(1,1)<<']';
    TMatrixTSym<double> symmetric;a.GetParamMatSym("mat",symmetric);o<<",\"symmetric\":["<<symmetric(0,0)<<','<<symmetric(0,1)<<','<<symmetric(1,0)<<','<<symmetric(1,1)<<']';
  } else throw std::runtime_error("Unknown mode");
  o<<"}\n";o.flush();if(!o)throw std::runtime_error("Write failed");
  std::cout<<"COMPLETE "<<tune<<' '<<mode<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 2;}
