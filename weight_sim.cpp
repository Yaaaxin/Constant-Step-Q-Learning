// Common-trajectory simulation of real and frozen-policy Q-learning.
// Standard C++17 + optional OpenMP; constants are supplied by paired_weight_comparison.py.
// Each (alpha, run) uses an independent mt19937_64 stream. Statistical units
// are independent RUNS, never the correlated observations within a run.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using A8 = std::array<double, 8>;
struct Record {
    std::vector<uint64_t> real_count, linear_count, real_entries, linear_entries;
    std::array<double, 5> real_mom{}, linear_mom{};
    uint64_t obs=0, fast_wrong=0;
    A8 qa{}, qb{}, la{}, lb{};
};

uint64_t mix_seed(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x = (x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
double unit(uint64_t x) { return (x>>11)*0x1.0p-53; }

template <typename T> void vec(std::ostream& o, const T& v) {
    o << '[';
    for (size_t i=0; i<v.size(); ++i) { if(i) o << ','; o << v[i]; }
    o << ']';
}

int main(int argc, char** argv) {
    if(argc != 3 && argc != 4) { std::cerr << "usage: weight_sim config.txt output.jsonl [--trace]\n"; return 2; }
    const bool trace=argc==4 && std::string(argv[3])=="--trace";
    std::ifstream in(argv[1]);
    uint64_t runs,T,burn,every,seed;
    int threads, na,nw;
    double gamma,ratio;
    in >> runs >> T >> burn >> every >> seed >> threads >> gamma >> ratio >> na >> nw;
    if(!in || !runs || T<=burn || !every || na<=0 || nw<=0 || threads<=0) return 2;
    std::vector<double> alphas(na), weights(nw);
    for(auto& a:alphas) in>>a;
    for(auto& w:weights) in>>w;
    A8 qstar{},p1{};
    for(auto& q:qstar) in>>q;
    for(auto& p:p1) in>>p;
    std::array<std::array<int,2>,8> next{};
    std::array<std::array<double,2>,8> reward{};
    std::array<int,8> absorb{},opt{};
    for(auto& v:next) for(auto& x:v) in>>x;
    for(auto& v:reward) for(auto& x:v) in>>x;
    for(auto& x:absorb) in>>x;
    for(int s=0;s<4;++s) {int a;in>>a;opt[s+1]=2*s+a;}
    if(!in) return 2;
    std::vector<Record> records(na*runs);
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for(int job=0; job<na*static_cast<int>(runs); ++job) {
        const int ai=job/runs;
        const double alpha=alphas[ai];
        std::mt19937_64 rng(mix_seed(seed ^ mix_seed(static_cast<uint64_t>(job))));
        Record& r=records[job];
        r.qa=r.qb=r.la=r.lb=qstar;
        r.real_count.resize(nw);r.linear_count.resize(nw);
        r.real_entries.resize(nw);r.linear_entries.resize(nw);
        std::vector<bool> prev_r(nw),prev_l(nw);
        int s=1+(rng()&3);
        for(uint64_t t=0;t<T;++t) {
            int x=2*(s-1)+(rng()&1);
            int k=unit(rng())>=p1[x];
            int s2=next[x][k];
            double rew=reward[x][k];
            const bool terminal=absorb[s2];
            const int base=terminal?0:2*(s2-1);
            double va=terminal?0.0:std::max(r.qa[base],r.qa[base+1]);
            double vb=terminal?0.0:std::max(r.qb[base],r.qb[base+1]);
            double vl=terminal?0.0:r.la[opt[s2]];
            double vm=terminal?0.0:r.lb[opt[s2]];
            r.qa[x]+=alpha*(rew+gamma*va-r.qa[x]);
            r.qb[x]+=ratio*alpha*(rew+gamma*vb-r.qb[x]);
            r.la[x]+=alpha*(rew+gamma*vl-r.la[x]);
            r.lb[x]+=ratio*alpha*(rew+gamma*vm-r.lb[x]);
            if(trace && job==0) {
                std::cerr<<std::setprecision(17)<<"{\"s\":"<<s<<",\"x\":"<<x<<",\"k\":"<<k<<",\"s2\":"<<s2;
                std::cerr<<",\"qa\":";vec(std::cerr,r.qa);std::cerr<<",\"qb\":";vec(std::cerr,r.qb);
                std::cerr<<",\"la\":";vec(std::cerr,r.la);std::cerr<<",\"lb\":";vec(std::cerr,r.lb);std::cerr<<"}\n";
            }
            s=terminal?1+(rng()&3):s2;
            if(t>=burn && (t-burn)%every==0) {
                ++r.obs;
                const double a=r.qa[1]-r.qa[0],b=r.qb[1]-r.qb[0];
                const double l=r.la[1]-r.la[0],m=r.lb[1]-r.lb[0];
                const std::array<double,5> rm={a,b,a*a,b*b,a*b},lm={l,m,l*l,m*m,l*m};
                for(int j=0;j<5;++j){r.real_mom[j]+=rm[j];r.linear_mom[j]+=lm[j];}
                r.fast_wrong+=(b<0);
                for(int j=0;j<nw;++j){
                    bool wr=a+weights[j]*(a-b)<0,wl=l+weights[j]*(l-m)<0;
                    r.real_count[j]+=wr;r.linear_count[j]+=wl;
                    r.real_entries[j]+=(wr&&!prev_r[j]);
                    r.linear_entries[j]+=(wl&&!prev_l[j]);
                    prev_r[j]=wr;prev_l[j]=wl;
                }
            }
        }
    }
    std::ofstream out(argv[2]);out<<std::setprecision(17);
    for(int ai=0;ai<na;++ai) for(uint64_t run=0;run<runs;++run){
        const Record&r=records[ai*runs+run];
        out<<"{\"alpha\":"<<alphas[ai]<<",\"run\":"<<run<<",\"observations\":"<<r.obs;
        out<<",\"real_count\":";vec(out,r.real_count);
        out<<",\"linear_count\":";vec(out,r.linear_count);
        out<<",\"real_entries\":";vec(out,r.real_entries);
        out<<",\"linear_entries\":";vec(out,r.linear_entries);
        out<<",\"real_moments_sum\":";vec(out,r.real_mom);
        out<<",\"linear_moments_sum\":";vec(out,r.linear_mom);
        out<<",\"fast_wrong_count\":"<<r.fast_wrong;
        out<<"}\n";
    }
    return out?0:1;
}
