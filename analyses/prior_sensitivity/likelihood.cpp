// Observed count likelihood on a fixed leaf, grouped by exposure and count.
#include <cmath>
#include <cstddef>

extern "C" void leaf_likelihood(int model, size_t n_v, size_t n_l, size_t n_s,
                                const double* v, const double* counts,
                                const double* lambda, const double* shape,
                                double* output) {
  for (size_t k=0; k<n_s; ++k) {
    const double t=shape[k];
    for (size_t j=0; j<n_l; ++j) {
      double sum=0;
      for (size_t i=0; i<n_v; ++i) {
        const double mu=lambda[j]*v[i];
        const double* f=counts+6*i;  // n (all counts), then n0,...,n4
        double ratio[5]={1,0,0,0,0};
        if (model==0) {
          const double c=1+2*mu/t;
          sum-=f[0]*2*mu/(1+std::sqrt(c));
          ratio[1]=mu/std::sqrt(c);
          for (int r=2; r<=4; ++r)
            ratio[r]=(2*mu/(t*c))*(1-1.5/r)*ratio[r-1]+
                     (mu*mu/(c*r*(r-1)))*ratio[r-2];
        } else {
          sum-=f[0]*t*std::log1p(mu/t);
          const double p=mu/(mu+t);
          for (int r=1; r<=4; ++r) ratio[r]=ratio[r-1]*p*(t+r-1)/r;
        }
        for(int r=1; r<=4; ++r)
          if(f[r+1]>0) sum+=f[r+1]*std::log(ratio[r]);
      }
      output[k*n_l+j]=sum;
    }
  }
}

// Posterior average of each test probability. Terms below 1e-25 in normalized
// quadrature weight can contribute at most the number of nodes times 1e-25.
extern "C" void test_probabilities(int model, size_t n_v, size_t n_l, size_t n_s,
                                   const double* v, const double* lambda,
                                   const double* shape, const double* weights,
                                   double* predicted) {
  for(size_t k=0; k<n_s; ++k) for(size_t j=0; j<n_l; ++j) {
    const double weight=weights[k*n_l+j];
    if(weight<1e-25) continue;
    const double t=shape[k];
    for(size_t i=0; i<n_v; ++i) {
      const double mu=lambda[j]*v[i];
      double p[5];
      if(model==0) {
        const double c=1+2*mu/t, h=std::sqrt(c);
        p[0]=std::exp(-2*mu/(1+h));
        p[1]=mu*p[0]/h;
        for(int r=2; r<=4; ++r)
          p[r]=(2*mu/(t*c))*(1-1.5/r)*p[r-1]+(mu*mu/(c*r*(r-1)))*p[r-2];
      } else {
        p[0]=std::exp(-t*std::log1p(mu/t));
        for(int r=1; r<=4; ++r) p[r]=p[r-1]*(mu/(mu+t))*(t+r-1)/r;
      }
      for(int r=0; r<=4; ++r) predicted[i*5+r]+=weight*p[r];
    }
  }
}
