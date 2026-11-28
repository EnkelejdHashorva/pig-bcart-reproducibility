#include <algorithm>
#include <cmath>
#include <vector>

// The frailty posterior moments give the log-rate score and curvature.
// Count k is capped at 4 in the archived analysis.
static double evaluate(double x, double t, int nv, const double* v,
                       const double* counts, double* score, double* curvature,
                       double* prob) {
    double lam = std::exp(x), result = x - lam;  // rate prior Gamma(1,1) and d lambda/dx
    double s = 1 - lam, h = -lam;
    for(int j=0; j<nv; ++j) {
        const double mu = lam*v[j];
        const double hroot = std::sqrt(1 + 2*mu/t);
        const double a = 1/hroot, omega = t*hroot;
        double ratio=1, logp = -2*mu/(hroot+1);
        for(int r=0; r<=4; ++r) {
            if(prob) prob[j*5+r] = std::exp(logp);
            const double cnt = counts[j*5+r], e = a*ratio;
            if(cnt) result += cnt*logp;
            const double ratio_next = (2*r+1)/omega + 1/ratio;
            if(score && cnt) {
                const double qe = mu*e;
                s += cnt*(r - qe);
                h += cnt*(-qe + qe*mu*(a*ratio_next-e));
            }
            if(r<4) logp += std::log(mu*e/(r+1));
            ratio = ratio_next;
        }
    }
    if(score) { *score=s; *curvature=h; }
    return result;
}

// Inputs are composite Legendre abscissae and log weights on log(tau),
// plus Gauss-Hermite abscissae and log weights for exp(-x*x).
extern "C" int integrate(int nv,const double* v,const double* counts,double rate,
                         int nt,const double* lt,const double* lwt,
                         int nh,const double* z,const double* lwh,
                         double log_norm,double* out) {
    int nout=4+5*nv;
    std::vector<double> sums(nout,0), pr(5*nv);
    double best=-INFINITY, mass=0;
    for(int it=0; it<nt; ++it) {
        const double t=std::exp(lt[it]);
        double mode=std::log(rate), s=0, h=0;
        for(int j=0; j<25; ++j) {
            evaluate(mode,t,nv,v,counts,&s,&h,nullptr);
            if(!(h<0) || !std::isfinite(s)) return 1;
            const double move=std::clamp(-s/h,-0.7,0.7);
            mode+=move;
            if(std::abs(move)<1e-9) break;
            if(j==24) return 2;
        }
        double scale=std::sqrt(-2/h);
        // Truncated Gamma(2,1) prior, including Jacobian to log shape.
        const double outer=lwt[it]+2*lt[it]-t-log_norm+std::log(scale);
        for(int ih=0; ih<nh; ++ih) {
            double x=mode+scale*z[ih], lam=std::exp(x);
            double lw=outer+lwh[ih]+z[ih]*z[ih]+
                      evaluate(x,t,nv,v,counts,nullptr,nullptr,pr.data());
            if(lw>best) {
                double fac=std::exp(best-lw); mass*=fac;
                for(double& val:sums) val*=fac;
                best=lw;
            }
            double w=std::exp(lw-best);
            mass+=w; sums[1]+=w*lam; sums[2]+=w*lam*lam; sums[3]+=w*t;
            for(int k=0;k<5*nv;++k) sums[4+k]+=w*pr[k];
        }
    }
    if(!(mass>0) || !std::isfinite(best)) return 3;
    out[0]=best+std::log(mass);
    for(int k=1;k<nout;++k) out[k]=sums[k]/mass;
    return 0;
}
