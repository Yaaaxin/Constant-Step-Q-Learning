// Paired stationary simulation of the additive-reward construction in SEPARATION.md.
// Each independent run has its own hashed seed; all schemes/alphas share its innovations.
// No compiler fast-math: replay is checked against an independent Python implementation.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

using State = std::array<double, 6>;  // real slow/fast, frozen slow/fast, matched real/frozen
constexpr int K = 8;
uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
uint64_t initial_seed(uint64_t seed, int run) {
    return mix(seed ^ mix(uint64_t(run) + UINT64_C(0xd1b54a32d192ed03)));
}
uint64_t next(uint64_t &state) {
    state += UINT64_C(0x9e3779b97f4a7c15);
    return mix(state);
}
double innovation(uint64_t word, bool binary) {
    return binary ? ((word & 1) ? 1. : -1.) : (2. * __builtin_popcountll(word) - 64.) / 8.;
}
void step(State &x, double alpha, double z) {
    const double steps[6] = {alpha, 2*alpha, alpha, 2*alpha, 2*alpha/3, 2*alpha/3};
    for (int k=0; k<6; ++k) {
        const double drift = (k==2 || k==3 || k==5)
            ? .2 + z - .2*x[k] : .2 + z - x[k] + .8*std::max(x[k], 0.);
        x[k] += steps[k] * drift;
    }
}
std::array<double,K> readout(const State &x) {
    return {x[0],x[2],1.5*x[0]-.5*x[1],1.5*x[2]-.5*x[3],
            2*x[0]-x[1],2*x[2]-x[3],x[4],x[5]};
}
struct Record { std::array<uint64_t,K> count{}; std::array<double,K> sum{},sq{}; };

int main(int argc, char **argv) {
  try {
    int runs=256, steps=500000, burn=10000, thin=5, threads=4, trace=0;
    uint64_t seed=20261112; bool binary=false; double init=1.;
    std::string output; std::vector<double> alphas;
    for (int i=1;i<argc;++i) {
        std::string key=argv[i];
        if (i+1>=argc) throw std::runtime_error("missing option value");
        std::string value=argv[++i];
        if(key=="--runs") runs=std::stoi(value);
        else if(key=="--steps") steps=std::stoi(value);
        else if(key=="--burn") burn=std::stoi(value);
        else if(key=="--thin") thin=std::stoi(value);
        else if(key=="--threads") threads=std::stoi(value);
        else if(key=="--seed") seed=std::stoull(value);
        else if(key=="--trace") trace=std::stoi(value);
        else if(key=="--initial") init=std::stod(value);
        else if(key=="--output") output=value;
        else if(key=="--noise") {
            if(value!="binary" && value!="binomial64") throw std::runtime_error("unknown noise");
            binary=value=="binary";
        } else if(key=="--alphas") {
            std::stringstream ss(value); std::string part;
            while(std::getline(ss,part,',')) alphas.push_back(std::stod(part));
        } else throw std::runtime_error("unknown option: "+key);
    }
    if(alphas.empty()) alphas={.15,.1,.07,.05};
    if(runs<2 || steps<=burn || burn<0 || thin<1 || threads<1 || trace<0 || output.empty())
        throw std::runtime_error("invalid configuration");
    for(double a:alphas) if(!(a>0 && a<=.5)) throw std::runtime_error("require 0 < alpha <= .5");
    std::ofstream out(output); if(!out) throw std::runtime_error("cannot write output");
    out << std::setprecision(17);
    if(trace) {
        uint64_t rng=initial_seed(seed,0); std::vector<State> x(alphas.size());
        for(auto &s:x) s.fill(init);
        out << "{\"initial\":"<<init<<",\"trace\":[";
        for(int t=0;t<trace;++t) {
            uint64_t word=next(rng); double z=innovation(word,binary);
            if(t) out<<',';
            out<<"{\"word_hex\":\""<<std::hex<<word<<std::dec<<"\",\"states\":[";
            for(size_t j=0;j<alphas.size();++j) {
                step(x[j],alphas[j],z); if(j) out<<','; out<<'[';
                for(int k=0;k<6;++k){if(k)out<<',';out<<x[j][k];} out<<']';
            } out<<"]}";
        } out<<"]}\n"; return 0;
    }
    const int na=int(alphas.size());
    std::vector<Record> rec(size_t(runs)*na);
    const int samples=(steps-1-burn)/thin+1;
    omp_set_num_threads(threads);
    #pragma omp parallel for schedule(static)
    for(int run=0;run<runs;++run) {
        uint64_t rng=initial_seed(seed,run);
        std::vector<State> x(na); for(auto &s:x)s.fill(init);
        for(int t=0;t<steps;++t) {
            double z=innovation(next(rng),binary);
            for(int j=0;j<na;++j) {
                step(x[j],alphas[j],z);
                if(t>=burn && (t-burn)%thin==0) {
                    auto v=readout(x[j]); auto &r=rec[size_t(run)*na+j];
                    for(int k=0;k<K;++k) {r.count[k]+=v[k]<0.;r.sum[k]+=v[k];r.sq[k]+=v[k]*v[k];}
                }
            }
        }
    }
    out<<"{\"noise\":\""<<(binary?"binary":"binomial64")<<"\",\"runs\":"<<runs
       <<",\"steps\":"<<steps<<",\"burn\":"<<burn<<",\"thin\":"<<thin
       <<",\"seed\":"<<seed<<",\"threads\":"<<threads<<",\"initial_gap\":"<<init<<",\"samples_per_run\":"<<samples
       <<",\"alphas\":[";
    for(int j=0;j<na;++j){if(j)out<<',';out<<alphas[j];} out<<"],\"records\":[";
    for(int run=0;run<runs;++run) {
        if(run)out<<',';out<<'[';
        for(int j=0;j<na;++j) {
            if(j)out<<',';const auto &r=rec[size_t(run)*na+j];out<<"{\"counts\":[";
            for(int k=0;k<K;++k){if(k)out<<',';out<<r.count[k];}out<<"],\"sum\":[";
            for(int k=0;k<K;++k){if(k)out<<',';out<<r.sum[k];}out<<"],\"sq\":[";
            for(int k=0;k<K;++k){if(k)out<<',';out<<r.sq[k];}out<<"]}";
        }out<<']';
    }out<<"]}\n";
    if(!out)throw std::runtime_error("output write failed");
  } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
}
