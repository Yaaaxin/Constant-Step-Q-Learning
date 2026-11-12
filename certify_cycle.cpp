// Integer-only enclosure of the controlled three-state, two-learner ODE.
// See THREE_STATE.md for the residual/contraction proof of the radius recursion.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
using I=__int128_t;
using V=std::array<long long,6>;
static constexpr long long G=1000000000000000LL;
I absolute(I x){return x>=0?x:-x;}
I ceil_pos(I n,I d){if(n<0||d<=0)throw std::runtime_error("invalid positive ceiling");return (n+d-1)/d;}
I nearest(I n,I d){return n>=0?(n+d/2)/d:-((-n+d/2)/d);}
long long narrow(I n){if(absolute(n)>I(1000000000000000000LL))throw std::runtime_error("range guard");return (long long)n;}
int main(int argc,char**argv){try{
  if(argc!=3)throw std::runtime_error("usage: certify_cycle CONTROL.txt STEP_DEN");
  const long long K=std::stoll(argv[2]);
  if(K<10||K>1000000||K%10)throw std::runtime_error("step denominator must be a multiple of 10, at most 1e6");
  std::ifstream in(argv[1]);long long cells,den;
  if(!(in>>cells>>den)||cells!=2400||den!=1000000000LL||G%den)throw std::runtime_error("invalid fixed-model control header");
  V y; y.fill(G);
  std::array<long long,2> radius{G,G};
  V negative_upper;negative_upper.fill(std::numeric_limits<long long>::max());
  std::array<long long,6> negative_step{};
  long long counter=0;
  for(long long cell=0;cell<cells;++cell){
    std::array<long long,3> mean;
    for(int j=0;j<3;++j){if(!(in>>mean[j])||absolute(mean[j])*2>=den)throw std::runtime_error("invalid mean");}
    for(long long sub=0;sub<K/10;++sub){
      V next;
      for(int l=0;l<2;++l){
        const I b=l+1;
        for(int j=0;j<3;++j){
          const int i=3*l+j, successor=3*l+(j+1)%3;
          const I input=G/20+I(mean[j])*(G/den);
          const I drift20=20*(input-y[i])+I(19)*std::max(y[successor],0LL);
          next[i]=narrow(I(y[i])+nearest(b*drift20,20*K));
        }
      }
      for(int l=0;l<2;++l){
        const I b=l+1;
        I jump=0;
        for(int j=0;j<3;++j)jump=std::max(jump,absolute(I(next[3*l+j])-y[3*l+j]));
        // exp(-b/(20K)) <= 20K/(20K+b); one grid unit covers Euler rounding.
        const I r=ceil_pos(I(20)*K*radius[l],I(20)*K+b)+1+ceil_pos(39*b*jump,40*K);
        radius[l]=narrow(r);
      }
      y=next;++counter;
      for(int l=0;l<2;++l)for(int j=0;j<3;++j){
        const int i=3*l+j;const long long upper=narrow(I(y[i])+radius[l]);
        if(upper<negative_upper[i]){negative_upper[i]=upper;negative_step[i]=counter;}
      }
    }
  }
  long long extra;if(in>>extra)throw std::runtime_error("extra control data");
  const I total_error=2*I(radius[0])+radius[1];
  std::cout<<"{\"states\":3,\"gamma\":\"19/20\",\"grid\":"<<G
           <<",\"step_denominator\":"<<K<<",\"steps\":"<<counter<<",\"point\":[";
  for(int j=0;j<6;++j)std::cout<<(j?",":"")<<y[j];
  std::cout<<"],\"radius\":["<<radius[0]<<","<<radius[1]<<"],\"RR_upper_numerators\":[";
  bool any=false;
  for(int j=0;j<3;++j){const long long upper=narrow(2*I(y[j])-y[3+j]+total_error);any=any||upper<0;std::cout<<(j?",":"")<<upper;}
  std::cout<<"],\"negative_witness_upper_numerators\":[";
  for(int j=0;j<6;++j)std::cout<<(j?",":"")<<negative_upper[j];
  std::cout<<"],\"negative_witness_step\":[";
  for(int j=0;j<6;++j)std::cout<<(j?",":"")<<negative_step[j];
  std::cout<<"],\"error_set_reached_uniformly\":"<<(any?"true":"false")<<"}\n";
  return any?0:2;
}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
