// Independent native radius nodes for a checkpointed C12 nu_mu QE projection.
// Reuse the previously qualified native density/bisection/Gauss helpers only.
#define main nuclear_radial_statistics_entry_not_called
#include "nuclear_radial.cxx"
#undef main
#include "catalogue_json.h"
#include "Framework/Utils/XmlParserUtils.h"

int main(int argc,char **argv)try {
 using namespace genie;
 if(argc!=8)throw std::runtime_error("nuclear_qel_radial_nodes PMAX CUTOFF SRC REMOVAL R0 ORDER OUTPUT");
 if(std::ifstream(argv[7]).good())throw std::runtime_error("Output exists");
 if(getenv("GXMLPATH")||getenv("GENIE_REWEIGHT")||getenv("GENIE_PDG_TABLE"))throw std::runtime_error("Unset native overrides");
 const double pmax=std::stod(argv[1]),cutoff=std::stod(argv[2]),src=std::stod(argv[3]),removal=std::stod(argv[4]),r0=std::stod(argv[5]);
 const int order=std::stoi(argv[6]);
 if(!(std::isfinite(pmax)&&std::isfinite(cutoff)&&std::isfinite(src)&&std::isfinite(removal)&&std::isfinite(r0)&&pmax>=.002&&pmax<5&&cutoff>0&&cutoff<=pmax&&src>0&&src<1&&removal>=0&&r0>0&&order>=2&&order<=64))throw std::runtime_error("Outside explicit correlated positive-removal profile");
 const int bins=int(1000*pmax);
 unsetenv("GXMLPATH");auto *run=RunOpt::Instance();run->SetTuneName("G21_11a_00_000");run->BuildTune();
 const auto *base=AlgFactory::Instance()->GetAlgorithm("genie::LocalFGM","Default");
 Registry config(base->GetConfig());config.UnLock();config.InhibitItemLocks();
 config.Set("LFG-MomentumMax",pmax);config.Set("LFG-MomentumCutOff",cutoff);config.Set("SRC-Fraction",src);
 config.Set("LFG-MomentumDependentErmv",true);config.Set("LFG-ForcePositiveErmv",true);config.Set("LFG-UseMBDistForNegativeErmv",false);
 const std::string prefix="RFG-NucRemovalE@Pdg=";std::string removal_key;
 for(const auto &entry:config.GetItemMap())if(entry.first.find(prefix)==0&&((std::stoll(entry.first.substr(prefix.size()))/10000)%1000==6)){removal_key=entry.first;break;}
 if(removal_key.empty())removal_key=prefix+"1000060120";config.Set(removal_key,removal);config.RestoreItemLocks();config.Lock();
 LocalFGM model;model.Configure(config);Target target(6,12,2112);
 const auto *vertex_base=AlgFactory::Instance()->GetAlgorithm("genie::VertexGenerator","Default");
 Registry vertex_config(vertex_base->GetConfig());vertex_config.UnLock();vertex_config.InhibitItemLocks();
 vertex_config.Set("NUCL-R0",r0);vertex_config.Set("VtxGenerationMethod",1);vertex_config.RestoreItemLocks();vertex_config.Lock();
 auto *vertex=AlgFactory::Instance()->AdoptAlgorithm("genie::VertexGenerator","Default");vertex->Configure(vertex_config);
 const double actual_r0=vertex->GetConfig().GetDouble("NUCL-R0");
 const double mass=target.HitNucMass(),rmax=3*actual_r0*std::pow(target.A(),1./3.);
 auto kf=[&](double radius){return model.LocalFermiMomentum(target,2112,radius);};
 double lo=0.,hi=rmax;
 for(int i=0;i<100;++i){const double a=lo+(hi-lo)/3,b=hi-(hi-lo)/3;if(kf(a)<kf(b))lo=a;else hi=b;}
 const double peak=(lo+hi)/2;
 std::vector<double> boundaries{0.,rmax};
 auto add=[&](double level){
  if(level>kf(0.)&&level<kf(peak))boundaries.push_back(crossing(kf,0.,peak,level));
  if(level>kf(rmax)&&level<kf(peak))boundaries.push_back(crossing(kf,peak,rmax,level));
 };
 const double fill_step=pmax/(bins-1);
 for(int i=1;i<bins;++i)add(i*fill_step);
 for(int i=1;i<=bins;++i){const double edge=i*pmax/bins,energy=std::sqrt(mass*mass+edge*edge)-removal;if(energy>mass)add(std::sqrt(energy*energy-mass*mass));}
 std::sort(boundaries.begin(),boundaries.end());boundaries.erase(std::unique(boundaries.begin(),boundaries.end()),boundaries.end());
 struct Node {size_t shell;double radius,weight;};std::vector<Node> nodes;double norm=0.;
 const auto rule=gauss(order);
 for(size_t shell=1;shell<boundaries.size();++shell){
  const double width=boundaries[shell]-boundaries[shell-1];
  for(auto [u,w]:rule){const double radius=boundaries[shell-1]+width*u,weight=width*w*radius*radius*utils::nuclear::Density(radius,target.A());nodes.push_back({shell-1,radius,weight});norm+=weight;}
 }
 if(!(std::isfinite(norm)&&norm>0))throw std::runtime_error("Invalid radial normalization");
 std::ofstream out(argv[7]);out<<std::setprecision(17)<<"{\"target\":[12,6,2112],\"profile\":\"explicit SRC, momentum-dependent positive removal, density vertex\",\"selected_removal_key\":"<<quote(removal_key)<<",\"nuclear_registry\":";registry(out,model.GetConfig());
 out<<",\"vertex_registry\":";registry(out,vertex->GetConfig());
 out<<",\"r0\":"<<actual_r0<<",\"radial_order\":"<<order<<",\"mass\":"<<mass<<",\"hbarc\":"<<1/units::fermi<<",\"rmax\":"<<rmax<<",\"fermi_peak_radius\":"<<peak<<",\"radial_normalization\":"<<norm<<",\"boundaries\":[";
 for(size_t i=0;i<boundaries.size();++i){if(i)out<<',';out<<boundaries[i];}
 out<<"],\"nodes\":[";
 for(size_t i=0;i<nodes.size();++i){if(i)out<<',';const auto &node=nodes[i];out<<"{\"shell\":"<<node.shell<<",\"radius\":"<<node.radius<<",\"weight\":"<<node.weight/norm<<'}';}
 out<<"],\"xml_search_path\":"<<quote(utils::xml::GetXMLPathList())<<",\"loaded_images\":[";
#ifdef __APPLE__
 for(uint32_t i=0;i<_dyld_image_count();++i){if(i)out<<',';out<<quote(_dyld_get_image_name(i));}
#endif
 out<<"]}\n";out.flush();if(!out)throw std::runtime_error("Write failed");
 std::cout<<"Native radial node export completed "<<nodes.size()<<" nodes in "<<boundaries.size()-1<<" shells; no cross-section calls\n";std::_Exit(0);
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
