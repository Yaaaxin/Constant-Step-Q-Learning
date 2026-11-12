// Independent binary rewards on a deterministic two-state A cycle; synchronous Q-learning.
// All learner variants use both current samples, and every target uses the OLD state vector.
#include <algorithm>
#include <array>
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

using State=std::array<std::array<double,2>,6>;
constexpr int K=8;
// Same specified generator/hashed-run initialization as the one-state simulator.
uint64_t mix(uint64_t z) {
    z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);return z^(z>>31);
}
uint64_t initial_seed(uint64_t seed,int run) {
    return mix(seed^mix(uint64_t(run)+UINT64_C(0xd1b54a32d192ed03)));
}
uint64_t next(uint64_t &state) {state+=UINT64_C(0x9e3779b97f4a7c15);return mix(state);}
void update(State &x,double alpha,uint64_t word,double gamma) {
    const double a=1-gamma;
    const std::array<double,2> z={(word&1)?1.:-1.,(word&2)?1.:-1.};
    const double steps[6]={alpha,2*alpha,alpha,2*alpha,2*alpha/3,2*alpha/3};
    for(int k=0;k<6;++k) {
        const auto old=x[k];const bool frozen=k==2||k==3||k==5;
        for(int i=0;i<2;++i) {
            double target=frozen?old[1-i]:std::max(old[1-i],0.);
            x[k][i]+=steps[k]*(a+z[i]-old[i]+gamma*target);
        }
    }
}
std::array<std::array<double,2>,4> gaps(const State &x) {
    std::array<std::array<double,2>,4> h;
    for(int i=0;i<2;++i)h[0][i]=2*x[0][i]-x[1][i];
    for(int i=0;i<2;++i)h[1][i]=2*x[2][i]-x[3][i];
    h[2]=x[4];h[3]=x[5];return h;
}
struct Record {std::array<uint64_t,K> counts{};std::array<double,K> sum{},sq{};};
int main(int argc,char**argv) {
  try {
    int runs=256,steps=600000,burn=10000,thin=5,threads=2,trace=0;
    uint64_t seed=20261113;double gamma=.875,initial=1.;std::string output;
    std::vector<double> alphas;
    for(int i=1;i<argc;++i) {
        std::string key=argv[i];if(i+1>=argc)throw std::runtime_error("missing option value");
        std::string value=argv[++i];
        if(key=="--runs")runs=std::stoi(value);
        else if(key=="--steps")steps=std::stoi(value);
        else if(key=="--burn")burn=std::stoi(value);
        else if(key=="--thin")thin=std::stoi(value);
        else if(key=="--threads")threads=std::stoi(value);
        else if(key=="--trace")trace=std::stoi(value);
        else if(key=="--seed")seed=std::stoull(value);
        else if(key=="--gamma")gamma=std::stod(value);
        else if(key=="--initial")initial=std::stod(value);
        else if(key=="--output")output=value;
        else if(key=="--alphas") {
            std::stringstream ss(value);std::string part;
            while(std::getline(ss,part,','))alphas.push_back(std::stod(part));
        } else throw std::runtime_error("unknown option: "+key);
    }
    if(alphas.empty())alphas={.15,.1,.07,.05};
    if(runs<2||steps<=burn||burn<0||thin<1||threads<1||trace<0||output.empty()||
       !(gamma>=0&&gamma<1)||!std::isfinite(initial))throw std::runtime_error("invalid configuration");
    for(double a:alphas)if(!(a>0&&a<=.5))throw std::runtime_error("require 0<alpha<=.5");
    std::ofstream out(output);if(!out)throw std::runtime_error("cannot write output");out<<std::setprecision(17);
    if(trace) {
        uint64_t rng=initial_seed(seed,0);std::vector<State>x(alphas.size());
        for(auto &s:x)for(auto &v:s)v.fill(initial);
        out<<"{\"initial\":"<<initial<<",\"gamma\":"<<gamma<<",\"trace\":[";
        for(int t=0;t<trace;++t) {
            uint64_t word=next(rng);if(t)out<<',';
            out<<"{\"word_hex\":\""<<std::hex<<word<<std::dec<<"\",\"states\":[";
            for(size_t j=0;j<alphas.size();++j) {
                update(x[j],alphas[j],word,gamma);if(j)out<<',';out<<'[';
                for(int k=0;k<6;++k){if(k)out<<',';out<<'['<<x[j][k][0]<<','<<x[j][k][1]<<']';}
                out<<']';
            }out<<"]}";
        }out<<"]}\n";return 0;
    }
    int na=int(alphas.size()),samples=(steps-1-burn)/thin+1;
    std::vector<Record> records(size_t(runs)*na);omp_set_num_threads(threads);
    #pragma omp parallel for schedule(static)
    for(int run=0;run<runs;++run) {
        uint64_t rng=initial_seed(seed,run);std::vector<State>x(na);
        for(auto &s:x)for(auto &v:s)v.fill(initial);
        for(int t=0;t<steps;++t) {
            uint64_t word=next(rng);
            for(int j=0;j<na;++j) {
                update(x[j],alphas[j],word,gamma);
                if(t>=burn&&(t-burn)%thin==0) {
                    auto h=gaps(x[j]);auto &r=records[size_t(run)*na+j];
                    for(int k=0;k<4;++k) {
                        bool policy=h[k][0]<0||h[k][1]<0;
                        r.counts[k]+=policy;r.counts[k+4]+=h[k][0]<0;
                        // Moments refer to state 0, including for the policy-error readouts.
                        for(int l:{k,k+4}){r.sum[l]+=h[k][0];r.sq[l]+=h[k][0]*h[k][0];}
                    }
                }
            }
        }
    }
    out<<"{\"model\":\"two_state_independent_binary_synchronous\",\"gamma\":"<<gamma
       <<",\"initial_gap\":"<<initial<<",\"runs\":"<<runs<<",\"steps\":"<<steps
       <<",\"burn\":"<<burn<<",\"thin\":"<<thin<<",\"threads\":"<<threads
       <<",\"seed\":"<<seed<<",\"samples_per_run\":"<<samples<<",\"alphas\":[";
    for(int j=0;j<na;++j){if(j)out<<',';out<<alphas[j];}out<<"],\"records\":[";
    for(int run=0;run<runs;++run) {
        if(run)out<<',';out<<'[';
        for(int j=0;j<na;++j) {
            if(j)out<<',';auto &r=records[size_t(run)*na+j];out<<"{\"counts\":[";
            for(int k=0;k<K;++k){if(k)out<<',';out<<r.counts[k];}out<<"],\"sum\":[";
            for(int k=0;k<K;++k){if(k)out<<',';out<<r.sum[k];}out<<"],\"sq\":[";
            for(int k=0;k<K;++k){if(k)out<<',';out<<r.sq[k];}out<<"]}";
        }out<<']';
    }out<<"]}\n";if(!out)throw std::runtime_error("output write failed");
  } catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
