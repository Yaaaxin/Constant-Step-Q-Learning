// IID random-scan Q-learning: one selected A state and one reward per update.
// The same (state,reward) sample feeds both coupled learners and both plain references.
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

using State=std::array<std::array<double,2>,8>;
constexpr int K=12;
uint64_t mix(uint64_t z){z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);return z^(z>>31);}
uint64_t initial_seed(uint64_t seed,int run){return mix(seed^mix(uint64_t(run)+UINT64_C(0xd1b54a32d192ed03)));}
uint64_t next(uint64_t &s){s+=UINT64_C(0x9e3779b97f4a7c15);return mix(s);}
double matched_step(double alpha){return 2*alpha*(2-3*alpha+2*alpha*alpha)/(6-11*alpha+6*alpha*alpha);}
void update(State &x,double alpha,uint64_t word,double gamma){
    int i=word&1;double z=(word&2)?1.:-1.;double beta=matched_step(alpha);
    const double steps[8]={alpha,2*alpha,alpha,2*alpha,2*alpha/3,2*alpha/3,beta,beta};
    for(int k=0;k<8;++k){
        bool frozen=k==2||k==3||k==5||k==7;
        double target=frozen?x[k][1-i]:std::max(x[k][1-i],0.);
        x[k][i]+=steps[k]*(1-gamma+z-x[k][i]+gamma*target);
    }
}
std::array<std::array<double,2>,6> gaps(const State &x){
    std::array<std::array<double,2>,6> h;
    for(int i=0;i<2;++i){h[0][i]=2*x[0][i]-x[1][i];h[1][i]=2*x[2][i]-x[3][i];}
    for(int k=2;k<6;++k)h[k]=x[k+2];return h;
}
struct Record{std::array<uint64_t,K>counts{};std::array<double,K>sum{},sq{};};
int main(int argc,char**argv){
  try{
    int runs=256,steps=1200000,burn=20000,thin=10,threads=2,trace=0;
    uint64_t seed=20261114;double gamma=.875,initial=1.;std::string output;std::vector<double>alphas;
    for(int i=1;i<argc;++i){
        std::string key=argv[i];if(i+1>=argc)throw std::runtime_error("missing option value");std::string v=argv[++i];
        if(key=="--runs")runs=std::stoi(v);else if(key=="--steps")steps=std::stoi(v);
        else if(key=="--burn")burn=std::stoi(v);else if(key=="--thin")thin=std::stoi(v);
        else if(key=="--threads")threads=std::stoi(v);else if(key=="--trace")trace=std::stoi(v);
        else if(key=="--seed")seed=std::stoull(v);else if(key=="--gamma")gamma=std::stod(v);
        else if(key=="--initial")initial=std::stod(v);else if(key=="--output")output=v;
        else if(key=="--alphas"){std::stringstream ss(v);std::string part;while(std::getline(ss,part,','))alphas.push_back(std::stod(part));}
        else throw std::runtime_error("unknown option: "+key);
    }
    if(alphas.empty())alphas={.15,.1,.07,.05};
    if(runs<2||steps<=burn||burn<0||thin<1||threads<1||trace<0||output.empty()||!(gamma>=0&&gamma<1)||!std::isfinite(initial))throw std::runtime_error("invalid configuration");
    for(double a:alphas)if(!(a>0&&a<=.5))throw std::runtime_error("require 0<alpha<=.5");
    std::ofstream out(output);if(!out)throw std::runtime_error("cannot write output");out<<std::setprecision(17);
    if(trace){
        uint64_t rng=initial_seed(seed,0);std::vector<State>x(alphas.size());for(auto &s:x)for(auto &v:s)v.fill(initial);
        out<<"{\"initial\":"<<initial<<",\"gamma\":"<<gamma<<",\"trace\":[";
        for(int t=0;t<trace;++t){
            uint64_t word=next(rng);if(t)out<<',';out<<"{\"word_hex\":\""<<std::hex<<word<<std::dec<<"\",\"states\":[";
            for(size_t j=0;j<alphas.size();++j){
                update(x[j],alphas[j],word,gamma);if(j)out<<',';out<<'[';
                for(int k=0;k<8;++k){if(k)out<<',';out<<'['<<x[j][k][0]<<','<<x[j][k][1]<<']';}out<<']';
            }out<<"]}";
        }out<<"]}\n";return 0;
    }
    int na=int(alphas.size()),samples=(steps-1-burn)/thin+1;std::vector<Record>rec(size_t(runs)*na);omp_set_num_threads(threads);
    #pragma omp parallel for schedule(static)
    for(int run=0;run<runs;++run){
        uint64_t rng=initial_seed(seed,run);std::vector<State>x(na);for(auto &s:x)for(auto &v:s)v.fill(initial);
        for(int t=0;t<steps;++t){
            uint64_t word=next(rng);
            for(int j=0;j<na;++j){
                update(x[j],alphas[j],word,gamma);
                if(t>=burn&&(t-burn)%thin==0){
                    auto h=gaps(x[j]);auto &r=rec[size_t(run)*na+j];
                    for(int k=0;k<6;++k){
                        r.counts[k]+=h[k][0]<0||h[k][1]<0;r.counts[k+6]+=h[k][0]<0;
                        for(int l:{k,k+6}){r.sum[l]+=h[k][0];r.sq[l]+=h[k][0]*h[k][0];}
                    }
                }
            }
        }
    }
    out<<"{\"model\":\"two_state_IID_single_state_asynchronous\",\"gamma\":"<<gamma<<",\"initial_gap\":"<<initial
       <<",\"runs\":"<<runs<<",\"steps\":"<<steps<<",\"burn\":"<<burn<<",\"thin\":"<<thin<<",\"threads\":"<<threads
       <<",\"seed\":"<<seed<<",\"samples_per_run\":"<<samples<<",\"alphas\":[";
    for(int j=0;j<na;++j){if(j)out<<',';out<<alphas[j];}out<<"],\"records\":[";
    for(int run=0;run<runs;++run){if(run)out<<',';out<<'[';
        for(int j=0;j<na;++j){if(j)out<<',';auto &r=rec[size_t(run)*na+j];out<<"{\"counts\":[";
            for(int k=0;k<K;++k){if(k)out<<',';out<<r.counts[k];}out<<"],\"sum\":[";
            for(int k=0;k<K;++k){if(k)out<<',';out<<r.sum[k];}out<<"],\"sq\":[";
            for(int k=0;k<K;++k){if(k)out<<',';out<<r.sq[k];}out<<"]}";
        }out<<']';
    }out<<"]}\n";if(!out)throw std::runtime_error("output write failed");
  }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
