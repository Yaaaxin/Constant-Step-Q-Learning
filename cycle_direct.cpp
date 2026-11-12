// Six-dimensional extension of phase_direct.py's forward/adjoint control method.
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" double cycle_objective(int n, double dt, double gamma, const double* u,
                                  double penalty, double margin, int frozen,
                                  double* grad, double* terminal) {
  constexpr int d=3;
  const double a=1-gamma;
  std::vector<double> g((n+1)*6,1.0);
  double cost=0;
  for(int k=0;k<n;++k) {
    for(int j=0;j<d;++j) {
      double m=u[3*k+j];
      cost+=dt*((1+m)*std::log1p(m)+(1-m)*std::log1p(-m))/2;
    }
    for(int l=0;l<2;++l) for(int j=0;j<d;++j) {
      const double b=l+1, x=g[6*k+3*l+j], z=g[6*k+3*l+(j+1)%d];
      g[6*(k+1)+3*l+j]=x+dt*b*(a+u[3*k+j]-x+gamma*(frozen?z:std::max(z,0.0)));
    }
  }
  for(int j=0;j<6;++j) terminal[j]=g[6*n+j];
  double h=2*terminal[0]-terminal[3];
  double violation=std::max(h+margin,0.0);
  cost+=penalty*violation*violation/2;
  double lam[6]={2*penalty*violation,0,0,-penalty*violation,0,0};
  for(int k=n-1;k>=0;--k) {
    for(int j=0;j<d;++j)
      grad[3*k+j]=dt*(std::atanh(u[3*k+j])+lam[j]+2*lam[3+j]);
    double prev[6];
    for(int l=0;l<2;++l) for(int j=0;j<d;++j) {
      const double b=l+1;
      prev[3*l+j]=(1-b*dt)*lam[3*l+j]+b*gamma*dt*
          ((frozen||g[6*k+3*l+j]>0)?1.0:0.0)*lam[3*l+(j+d-1)%d];
    }
    for(int j=0;j<6;++j) lam[j]=prev[j];
  }
  return cost;
}
