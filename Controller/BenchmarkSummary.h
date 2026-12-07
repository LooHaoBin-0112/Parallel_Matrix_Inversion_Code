#ifndef BENCHMARK_SUMMARY_H
#define BENCHMARK_SUMMARY_H
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <utility>
namespace benchmark_summary {
struct Record {
    size_t n=0; std::string method; int count=0;
    double mean=0, sd=0, pipeline=0, maxResidual=0, relativeResidual=0, maxReferenceError=0;
    std::string status;
};
inline std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> f; std::stringstream s(line); std::string x;
    while(std::getline(s,x,',')) f.push_back(x);
    if(!line.empty() && line.back()==',') f.emplace_back();
    return f;
}
inline bool positiveSize(const std::string& s,size_t& v) {
    try { size_t used=0; auto x=std::stoull(s,&used); if(used!=s.size()||x==0)return false; v=(size_t)x; return true; } catch(...){return false;}
}
inline bool number(const std::string& s,double& v) {
    try { size_t used=0; v=std::stod(s,&used); return used==s.size()&&std::isfinite(v)&&v>=0; } catch(...){return false;}
}
// Keep the last summary for each matrix size and process/thread count to remove stale duplicate records.
inline std::vector<Record> readRecords(const std::filesystem::path& path,const std::string& expected) {
    std::map<std::pair<size_t,int>,Record> latest;
    std::ifstream in(path); if(!in)return {};
    std::string line; std::getline(in,line);
    while(std::getline(in,line)) {
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        auto f=splitCsvLine(line);
        if(f.size()<14||f[3]!="SUMMARY"||f[1]!=expected)continue;
        Record r; if(!positiveSize(f[0],r.n)||!number(f[8],r.mean)||r.mean<=0||
            !number(f[9],r.sd)||!number(f[11],r.maxResidual)||!number(f[12],r.relativeResidual)||!number(f[13],r.maxReferenceError))continue;
        r.method=f[1]; r.status=f[10];
        if(expected=="Sequential")r.count=1;
        else if(expected=="OpenMP"||expected=="MPI") {
            try {size_t used=0;r.count=std::stoi(f[2],&used);if(used!=f[2].size()||r.count<1)continue;}catch(...){continue;}
        } else if(expected=="CUDA") {
            r.count=0;if(!number(f[6],r.pipeline))continue;
        } else continue;
        latest[{r.n,r.count}]=r;
    }
    std::vector<Record> out; for(auto& item:latest)out.push_back(item.second); return out;
}
inline int generateAndDisplay(const std::filesystem::path& root) {
    const auto dir=root/"Results";
    auto seq=readRecords(dir/"sequential.csv","Sequential");
    auto omp=readRecords(dir/"openmp.csv","OpenMP");
    auto mpi=readRecords(dir/"mpi.csv","MPI");
    auto cuda=readRecords(root/"CUDA"/"Results"/"cuda.csv","CUDA");
    std::map<size_t,Record> base;
    for(const auto& r:seq)if(r.status=="PASS")base[r.n]=r;
    if(base.empty()){std::cerr<<"No valid Sequential SUMMARY records. Run Sequential first.\n";return 1;}
    struct Row {size_t n;std::string method,units;int count;double ts,tsd,tp,tpd,speed,eff,pipeline,maxr,rel,maxref;std::string status;};
    std::vector<Row> rows;
    auto add=[&](const Record& r,bool gpu){
        if(r.status!="PASS")return;auto b=base.find(r.n);if(b==base.end())return;
        if(!gpu&&r.method=="Sequential"){rows.push_back({r.n,"Sequential","-",1,r.mean,r.sd,r.mean,r.sd,1,0,0,r.maxResidual,r.relativeResidual,0.0,r.status});return;}
        double speed=b->second.mean/r.mean;
        double eff=(!gpu&&r.count>0)?speed/r.count:0;
        rows.push_back({r.n,gpu?"CUDA":r.method,gpu?"GPU":r.method=="MPI"?"Processes":"Threads",r.count,
            b->second.mean,b->second.sd,r.mean,r.sd,speed,eff,r.pipeline,r.maxResidual,r.relativeResidual,r.maxReferenceError,r.status});
    };
    for(auto&r:seq)add(r,false);for(auto&r:omp)add(r,false);for(auto&r:mpi)add(r,false);for(auto&r:cuda)add(r,true);
    std::sort(rows.begin(),rows.end(),[](const Row&a,const Row&b){if(a.n!=b.n)return a.n<b.n;if(a.method!=b.method)return a.method<b.method;return a.count<b.count;});
    std::ofstream out(dir/"performance_summary.csv",std::ios::trunc);
    if(!out){std::cerr<<"Unable to create performance_summary.csv\n";return 1;}
    out<<"Matrix Size,Original Matrix,Augmented Matrix,Method,Parallel Units,Parallel Count,Sequential Mean (ms),Sequential SD (ms),Execution Mean (ms),Execution SD (ms),Speedup,Efficiency,GPU Pipeline Mean (ms),Maximum Absolute Residual,Relative Residual,Maximum Reference Error,Verification\n";
    out<<std::fixed<<std::setprecision(8);
    std::cout<<"\n"<<std::string(190,'=')<<"\nCOMPLETE BENCHMARK COMPARISON SUMMARY\n";
    std::cout<<"Speedup = Sequential Mean / Execution Mean; Efficiency = Speedup / CPU Threads or MPI Processes.\n";
    std::cout<<"CUDA speedup uses End-to-End Mean; GPU Pipeline Mean is shown separately. CUDA efficiency is N/A.\n";
    std::cout<<"Duplicate historical SUMMARY rows: latest row for each matrix size/count is retained.\n";
    std::cout<<std::string(190,'-')<<"\n";
    std::cout<<std::left<<std::setw(7)<<"N"<<std::setw(12)<<"Method"<<std::setw(9)<<"P"<<std::right
        <<std::setw(13)<<"Seq Mean"<<std::setw(11)<<"Seq SD"<<std::setw(13)<<"Mean"<<std::setw(11)<<"SD"
        <<std::setw(11)<<"Speedup"<<std::setw(11)<<"Eff.(%)"<<std::setw(13)<<"GPU Pipe"
        <<std::setw(15)<<"Max Abs Res"<<std::setw(15)<<"Rel Residual"<<std::setw(17)<<"Max Ref Error"<<"  Status\n";
    std::cout<<std::string(190,'-')<<"\n";
    for(const auto&r:rows){
        std::cout<<std::left<<std::setw(7)<<r.n<<std::setw(12)<<r.method<<std::setw(9)<<(r.count==0?"-":std::to_string(r.count))
            <<std::right<<std::fixed<<std::setprecision(4)<<std::setw(13)<<r.ts<<std::setw(11)<<r.tsd
            <<std::setw(13)<<r.tp<<std::setw(11)<<r.tpd
            <<std::setprecision(3)<<std::setw(11)<<r.speed<<std::setw(11);
        if(r.method=="CUDA"||r.method=="Sequential")std::cout<<std::setw(11)<<"N/A";
        else std::cout<<std::fixed<<std::setprecision(2)<<std::setw(10)<<(r.eff*100.0)<<"%";
        std::cout<<std::fixed<<std::setprecision(4)<<std::setw(13);
        if(r.method=="CUDA")std::cout<<r.pipeline;else std::cout<<"N/A";
        std::cout<<std::scientific<<std::setprecision(3)<<std::setw(15)<<r.maxr<<std::setw(15)<<r.rel<<std::setw(17)<<r.maxref<<"  "<<r.status<<"\n";
        out<<r.n<<","<<r.n<<"x"<<r.n<<","<<r.n<<"x"<<(2*r.n)<<","<<r.method<<","<<r.units<<","
            <<(r.count==0?"":std::to_string(r.count))<<","<<r.ts<<","<<r.tsd<<","<<r.tp<<","<<r.tpd<<","<<r.speed<<",";
        if(r.method!="CUDA"&&r.method!="Sequential")out<<r.eff;
        out<<",";if(r.method=="CUDA")out<<r.pipeline;
        out<<","<<r.maxr<<","<<r.rel<<","<<r.maxref<<","<<r.status<<"\n";
    }
    out.close();std::cout<<std::string(190,'-')<<"\nRows exported: "<<rows.size()<<"\nCSV: "<<(dir/"performance_summary.csv").string()
        <<"\nOnly PASS records with a matching PASS Sequential baseline are included.\n"<<std::string(190,'=')<<"\n\n";
    return rows.empty()?1:0;
}
}
#endif
