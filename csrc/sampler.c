/* Joint current-trial sampler with a Gaussian or Student-t intercept. */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define PI M_PI
#define QMAX 8


/* --------------------------------------------------------------------------- */
/* RNG: xoshiro256** seeded by splitmix64.                                      */
/* --------------------------------------------------------------------------- */
typedef struct {
    uint64_t s[4];
    /* cached spare standard normal (Box-Muller produces two at a time) */
    int has_spare;
    double spare;
} rng_t;

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t rotl(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t sm = seed;
    for (int i = 0; i < 4; i++) r->s[i] = splitmix64(&sm);
    r->has_spare = 0;
    r->spare = 0.0;
    /* warm up a few draws */
    for (int i = 0; i < 16; i++) {
        uint64_t s0 = r->s[0], s1 = r->s[1], s2 = r->s[2], s3 = r->s[3];
        (void)s0; (void)s1; (void)s2; (void)s3;
        uint64_t t = r->s[1] << 17;
        r->s[2] ^= r->s[0];
        r->s[3] ^= r->s[1];
        r->s[1] ^= r->s[2];
        r->s[0] ^= r->s[3];
        r->s[2] ^= t;
        r->s[3] = rotl(r->s[3], 45);
    }
}

static inline uint64_t rng_next(rng_t *r) {
    const uint64_t result = rotl(r->s[1] * 5, 7) * 9;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl(r->s[3], 45);
    return result;
}

/* uniform in (0,1): use top 53 bits, strictly in (0,1). */
static inline double rng_uniform(rng_t *r) {
    uint64_t x = rng_next(r);
    /* 53-bit mantissa; map to [0,1). Add tiny floor to avoid exact 0. */
    double u = (double)(x >> 11) * (1.0 / 9007199254740992.0);
    if (u <= 0.0) u = 2.2250738585072014e-308;
    if (u >= 1.0) u = 1.0 - 1e-16;
    return u;
}

/* standard normal via Box-Muller (cache the spare). */
static inline double rng_normal(rng_t *r) {
    if (r->has_spare) {
        r->has_spare = 0;
        return r->spare;
    }
    double u1 = rng_uniform(r);
    double u2 = rng_uniform(r);
    double rad = sqrt(-2.0 * log(u1));
    double ang = 2.0 * PI * u2;
    r->spare = rad * sin(ang);
    r->has_spare = 1;
    return rad * cos(ang);
}

/* gamma(shape a, scale 1) via Marsaglia-Tsang, with a<1 boost. */
static double rng_gamma(rng_t *r, double a) {
    if (a <= 0.0) return 0.0;
    if (a < 1.0) {
        double u = rng_uniform(r);
        return rng_gamma(r, a + 1.0) * pow(u, 1.0 / a);
    }
    double d = a - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x, v;
        do {
            x = rng_normal(r);
            v = 1.0 + c * x;
        } while (v <= 0.0);
        v = v * v * v;
        double u = rng_uniform(r);
        double x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2) return d * v;
        if (log(u) < 0.5 * x2 + d * (1.0 - v + log(v))) return d * v;
    }
}


/* --------------------------------------------------------------------------- */
/* Dense linear algebra for the q x q SPD system. Column-major not needed; we   */
/* store small matrices row-major in flat arrays of length q*q.                  */
/* --------------------------------------------------------------------------- */

/* Cholesky: A = L L^T, lower-triangular L (row-major, q x q). Returns 0 on ok. */
static int chol(const double *A, double *L, int q) {
    for (int i = 0; i < q * q; i++) L[i] = 0.0;
    for (int i = 0; i < q; i++) {
        for (int j = 0; j <= i; j++) {
            double sum = A[i * q + j];
            for (int k = 0; k < j; k++) sum -= L[i * q + k] * L[j * q + k];
            if (i == j) {
                if (sum <= 0.0) return 1;
                L[i * q + j] = sqrt(sum);
            } else {
                L[i * q + j] = sum / L[j * q + j];
            }
        }
    }
    return 0;
}

/* Solve L x = b (forward), L lower-triangular row-major. */
static void fwd_solve(const double *L, const double *b, double *x, int q) {
    for (int i = 0; i < q; i++) {
        double sum = b[i];
        for (int k = 0; k < i; k++) sum -= L[i * q + k] * x[k];
        x[i] = sum / L[i * q + i];
    }
}

/* Solve L^T x = b (backward), L lower-triangular row-major. */
static void bwd_solve(const double *L, const double *b, double *x, int q) {
    for (int i = q - 1; i >= 0; i--) {
        double sum = b[i];
        for (int k = i + 1; k < q; k++) sum -= L[k * q + i] * x[k];
        x[i] = sum / L[i * q + i];
    }
}

/* Solve A x = b given chol(A)=L: forward then backward. */
static void chol_solve(const double *L, const double *b, double *x,
                       double *tmp, int q) {
    fwd_solve(L, b, tmp, q);
    bwd_solve(L, tmp, x, q);
}

/* Binary IMH. Laplace approximations enter only the fixed proposal. */
typedef struct {
    const double *D, *y;
    int n, q;
    double rt, rb, df;
} logistic;

typedef struct {
    int id;
    double mu, P, base, mode[QMAX], L[QMAX*QMAX], weight, log_norm;
    double prior, proposal;
} kernel;

static double intercept(const kernel *k, double x, double df) {
    double d = x-k->mu, v = k->P*d*d;
    return df > 0 ? -0.5*(df+1)*log1p(v/df) : -0.5*v;
}

static inline double predictor(const double *restrict row, const double *restrict x, int q) {
    double e = 0;
    if (q == 8) {
        for (int j=0; j<8; ++j) e += row[j]*x[j];
    } else {
        for (int j=0; j<q; ++j) e += row[j]*x[j];
    }
    return e;
}

static double logistic_loglik(const double *restrict D, const double *restrict y,
                              const double *restrict x, int n, int q) {
    double ll = 0;
    for (int i=0; i<n;) {
        /* Accumulate product(1+t) - 1 without subtraction. Each block
           stays below 2^32 and preserves tiny softplus terms via log1p. */
        double excess = 0, linear = 0;
        int end = n-i > 32 ? i+32 : n;
        for (; i<end; ++i) {
            double e = predictor(D + (size_t)i*q, x, q);
            double margin = y[i] > 0.5 ? e : -e;
            linear += margin < 0 ? margin : 0;
            excess += (1.0 + excess) * exp(-fabs(e));
        }
        ll += linear - log1p(excess);
    }
    return ll;
}

static double common_logp(const logistic *a, const double *x) {
    double lp = logistic_loglik(a->D, a->y, x, a->n, a->q);
    for (int j=1; j<a->q; ++j) lp -= 0.5*(j==1?a->rt:a->rb)*x[j]*x[j];
    return lp;
}

static int laplace(const logistic *a, kernel *k) {
    int q = a->q;
    double *x = k->mode, H[QMAX*QMAX], grad[QMAX], step[QMAX], tmp[QMAX];
    double lp = common_logp(a,x) + intercept(k,x[0],a->df);
    for (int it=0; it<=30; ++it) {
        memset(H,0,sizeof H);
        double d = x[0]-k->mu, v = k->P*d*d;
        double prec = a->df>0 ? k->P*(a->df+1)/(a->df+v) : k->P;
        grad[0] = -prec*d;
        H[0] = a->df>0 ? prec*(a->df-v)/(a->df+v) : prec;
        for (int j=1; j<q; ++j) {
            H[j*q+j] = j==1 ? a->rt : a->rb;
            grad[j] = -H[j*q+j]*x[j];
        }
        for (int i=0; i<a->n; ++i) {
            const double *restrict row = a->D + (size_t)i*q;
            double e = predictor(row, x, q);
            double t = exp(-fabs(e)), w = t/((1+t)*(1+t));
            double r = a->y[i] ? (e>0?t:1)/(1+t) : -(e>0?1:t)/(1+t);
            for (int j=0; j<q; ++j) {
                grad[j] += row[j]*r;
                for (int h=0; h<=j; ++h) H[j*q+h] += w*row[j]*row[h];
            }
        }
        /* A t prior can have negative curvature far from its center.
           Use its positive scale-mixture precision for the direction then. */
        if (chol(H,k->L,q)) {
            if (a->df>0) H[0] += prec - prec*(a->df-v)/(a->df+v);
            for (int j=0; j<q; ++j) H[j*q+j] += 1e-9;
            if (chol(H,k->L,q)) return 0;
        }
        double norm = 0;
        for (int j=0; j<q; ++j) norm = fmax(norm,fabs(grad[j]));
        if (norm<1e-9 || it==30) break;
        chol_solve(k->L,grad,step,tmp,q);
        double next = lp;
        for (double f=1; f>1e-16; f*=0.5) {
            for (int j=0; j<q; ++j) tmp[j] = x[j]+f*step[j];
            next = common_logp(a,tmp)+intercept(k,tmp[0],a->df);
            if (next>lp) break;
        }
        if (!(next>lp)) break;
        memcpy(x,tmp,q*sizeof(double));
        lp = next;
    }
    for (int j=0; j<q; ++j) k->log_norm += log(k->L[j*q+j]);
    k->weight = k->base + lp - k->log_norm;
    return isfinite(k->weight);
}

static const double nu = 8.0, scale = 1.0;

static void densities(const logistic *a, kernel *ks, int m, const double *x,
                      double *lp, double *lg, double *wt) {
    double peak = -INFINITY, top = -INFINITY;
    int q = a->q;
    for (int s=0; s<m; ++s) {
        kernel *k = ks+s;
        double dist = 0;
        for (int j=0; j<q; ++j) {
            double z = 0;
            for (int h=j; h<q; ++h) z += k->L[h*q+j]*(x[h]-k->mode[h]);
            dist += z*z;
        }
        k->proposal = k->log_norm - 0.5*(nu+q)*log1p(dist/(scale*scale*nu));
        k->prior = k->base + intercept(k,x[0],a->df);
        peak = fmax(peak,k->prior);
        top = fmax(top,k->proposal);
    }
    double sum = 0, total = 0;
    for (int s=0; s<m; ++s) {
        sum += (wt[s] = exp(ks[s].prior-peak));
        total += exp(ks[s].proposal-top);
    }
    for (int s=0; s<m; ++s) wt[s] /= sum;
    *lp = common_logp(a,x) + peak + log(sum);
    *lg = top + log(total);
}

static int binary_imh(logistic a, rng_t *rng, int count, const double *pi,
                      const double *mu, const double *P, const double *mask,
                      const double *units, int K, int draws, int tune,
                      double *out, double *alloc, double *prob) {
    int q = a.q, m = 0, ok = 0;
    if (q<2 || q>QMAX) return 0;
    kernel *ks = calloc(count,sizeof(kernel));
    double *wt = calloc(count,sizeof(double)), *trial = calloc(count,sizeof(double));
    if (!ks || !wt || !trial) goto done;
    double peak = -INFINITY, sum = 0;
    for (int i=0; i<count; ++i) {
        if (!isfinite(pi[i])) continue;
        kernel *k = &ks[m++];
        k->id = i;
        k->mu = mu[i];
        k->P = P[i];
        k->base = pi[i]+0.5*log(P[i]);
        if (!laplace(&a,k)) goto done;
        peak = fmax(peak,k->weight);
    }
    if (!m) goto done;
    for (int s=0; s<m; ++s) sum += (ks[s].weight = exp(ks[s].weight-peak));
    for (int s=0; s<m; ++s) {
        ks[s].weight = 0.98*ks[s].weight/sum + 0.02/m;
        ks[s].log_norm += log(ks[s].weight);
    }
    double x[QMAX]={0}, y[QMAX], z[QMAX], lp=0, lg=0, any=0;
    int accepted = 0;
    for (int it=-1; it<tune+draws; ++it) {
        int rw = !prob && tune>=200 && it>=200 && accepted<50 && it%2;
        int s = 0;
        if (m>1) {
            double u = rng_uniform(rng);
            while (s<m-1 && u>=ks[s].weight) u -= ks[s++].weight;
        }
        for (int j=0; j<q; ++j) z[j] = rng_normal(rng);
        bwd_solve(ks[s].L,z,y,q);
        double f = rw ? 2.38/sqrt(q) : scale*sqrt(nu/(2*rng_gamma(rng,nu/2)));
        for (int j=0; j<q; ++j) y[j] = (rw?x[j]:ks[s].mode[j])+f*y[j];
        double np, ng;
        densities(&a,ks,m,y,&np,&ng,trial);
        if (it==-1 && (!isfinite(np) || !isfinite(ng))) goto done;
        if (it==-1 || log(rng_uniform(rng)) < (np-lp) + (rw?0:lg-ng)) {
            memcpy(x,y,q*sizeof(double));
            lp = np;
            lg = ng;
            double *swap = wt;
            wt = trial;
            trial = swap;
            if (it>=0 && it<200) ++accepted;
        }
        if (it<tune) continue;
        out[it-tune] = x[1];
        if (prob) for (int h=0; h<m; ++h) {
            int id = ks[h].id;
            if (id) any += wt[h];
            for (int j=0; j<K; ++j) alloc[j] += wt[h]*mask[id*K+j]*units[j];
        }
    }
    for (int j=0; j<K; ++j) alloc[j] /= draws;
    if (prob) *prob = any/draws;
    ok = 1;
done:
    free(ks);
    free(wt);
    free(trial);
    return ok;
}

/* The exported Gibbs sampler.                                                  */
/* --------------------------------------------------------------------------- */
EXPORT void gibbs_v2(const double *D, const double *y, int n, int q,
                     int is_binary, double beta0_mean0, double beta0_prec0,
                     double prior_df, double weak_theta_var, double b_var,
                     int n_draws, int n_tune, unsigned long long seed,
                     double *theta_out) {
    rng_t rng;
    rng_seed(&rng, (uint64_t)seed);

    if (is_binary) {
        double zero = 0;
        logistic a = {D,y,n,q,1/weak_theta_var,1/b_var,prior_df};
        if (!binary_imh(a,&rng,1,&zero,&beta0_mean0,&beta0_prec0,NULL,NULL,0,
                        n_draws,n_tune,theta_out,NULL,NULL))
            for (int i=0; i<n_draws; ++i) theta_out[i] = NAN;
        return;
    }

    double *DtD = (double *)malloc(sizeof(double) * q * q);
    double *Dty = (double *)malloc(sizeof(double) * q);
    for (int a = 0; a < q; a++) {
        Dty[a] = 0.0;
        for (int b = 0; b < q; b++) DtD[a * q + b] = 0.0;
    }
    for (int i = 0; i < n; i++) {
        const double *Di = D + (size_t)i * q;
        for (int a = 0; a < q; a++) {
            Dty[a] += Di[a] * y[i];
            double dia = Di[a];
            for (int b = 0; b < q; b++) DtD[a * q + b] += dia * Di[b];
        }
    }

    /* Prior diagonal precisions / means for phi. */
    double P0[QMAX], m0[QMAX];
    P0[0] = 0.0;
    P0[1] = 1.0 / weak_theta_var;
    for (int j = 2; j < q; j++) P0[j] = 1.0 / b_var;
    for (int j = 0; j < q; j++) m0[j] = 0.0;

    /* Working scratch. */
    double Lam[QMAX * QMAX], L[QMAX * QMAX];
    double rhs[QMAX], phi[QMAX], mean[QMAX], zvec[QMAX], noise[QMAX], tmp[QMAX];

    /* Initialise phi by ridge-regularised least squares on the working response.
     * A0 = DtD + I; rhs0 = D' yw, yw = y. */
    {
        double A0[QMAX * QMAX]={0}, rhs0[QMAX];
        for (int a = 0; a < q; a++) {
            for (int b = 0; b < q; b++) A0[a * q + b] = DtD[a * q + b];
            A0[a * q + a] += 1.0;
            rhs0[a] = 0.0;
        }
        for (int i = 0; i < n; i++) {
            const double *Di = D + (size_t)i * q;
            double yw = y[i];
            for (int a = 0; a < q; a++) rhs0[a] += Di[a] * yw;
        }
        if (chol(A0, L, q) != 0) {
            /* fall back: heavier ridge */
            for (int a = 0; a < q; a++) A0[a * q + a] += 10.0;
            chol(A0, L, q);
        }
        chol_solve(L, rhs0, phi, tmp, q);
    }

    /* sigma init: residual RMS. */
    double sigma;
    {
        double ssr = 0.0;
        for (int i = 0; i < n; i++) {
            const double *Di = D + (size_t)i * q;
            double dp = 0.0;
            for (int a = 0; a < q; a++) dp += Di[a] * phi[a];
            double rr = y[i] - dp;
            ssr += rr * rr;
        }
        int denom = (n - q) > 1 ? (n - q) : 1;
        sigma = sqrt(ssr / denom);
        if (sigma < 1e-2) sigma = 1e-2;
    }

    double step_sig = 0.2, acc_sig = 0, tot = 0;
    int total = n_tune + n_draws;
    for (int it = 0; it < total; it++) {
        double delta = phi[0] - beta0_mean0;
        double tau = prior_df > 0 ?
            2 * rng_gamma(&rng, (prior_df + 1) / 2) /
            (prior_df + beta0_prec0 * delta * delta) : 1;
        P0[0] = beta0_prec0 * tau;
        m0[0] = beta0_mean0;

        /* ---- phi update (Gaussian block) ---- */
        {
            double inv_s2 = 1.0 / (sigma * sigma);
            for (int a = 0; a < q; a++) {
                rhs[a] = Dty[a] * inv_s2;
                for (int b = 0; b < q; b++) Lam[a * q + b] = DtD[a * q + b] * inv_s2;
            }
        }
        for (int j = 0; j < q; j++) {
            Lam[j * q + j] += P0[j];
            rhs[j] += P0[j] * m0[j];
        }
        /* L = chol(Lam); mean = solve(Lam, rhs); z ~ N(0,I); noise = solve(L^T, z) */
        chol(Lam, L, q);
        chol_solve(L, rhs, mean, tmp, q);
        for (int a = 0; a < q; a++) zvec[a] = rng_normal(&rng);
        bwd_solve(L, zvec, noise, q);
        for (int a = 0; a < q; a++) phi[a] = mean[a] + noise[a];

        /* ---- sigma update (continuous), MH on log sigma ---- */
        if (!is_binary) {
            double ssr = 0.0;
            for (int i = 0; i < n; i++) {
                const double *Di = D + (size_t)i * q;
                double dp = 0.0;
                for (int a = 0; a < q; a++) dp += Di[a] * phi[a];
                double rr = y[i] - dp;
                ssr += rr * rr;
            }
            double ls = log(sigma);
            double lp = -n * ls - 0.5 * ssr / (sigma * sigma)
                        - 0.125 * sigma * sigma + ls;
            double ls_p = ls + step_sig * rng_normal(&rng);
            double sp = exp(ls_p);
            double lp_p = -n * ls_p - 0.5 * ssr / (sp * sp)
                          - 0.125 * sp * sp + ls_p;
            if (log(rng_uniform(&rng) + 1e-300) < lp_p - lp) {
                sigma = sp;
                if (it < n_tune) acc_sig += 1.0;
            }
        }

        /* ---- adapt during warmup ---- */
        if (it < n_tune) {
            tot += 1.0;
            if ((it + 1) % 50 == 0 && tot > 0.0) {
                if (!is_binary) {
                    double ar = acc_sig / tot;
                    step_sig *= (ar > 0.4) ? 1.15 : ((ar < 0.25) ? 0.85 : 1.0);
                }
                acc_sig = 0;
                tot = 0.0;
            }
        } else {
            int i_store = it - n_tune;
            theta_out[i_store] = phi[1];
        }
    }
    free(DtD); free(Dty);
}

static double collapsed_log_weight(double log_pi, double mu, double p, double q, double r) {
    double v_eff = 1.0 / p + 1.0 / q;
    double diff = mu - r / q;
    return log_pi - 0.5 * log(v_eff) - 0.5 * diff * diff / v_eff;
}

EXPORT int verify_numerics(void) {
    const double D[] = {1,0,1,1}, y[] = {1,0}, x[] = {100,-200};
    logistic a = {D,y,2,2,0,0,0};
    if (fabs(common_logp(&a,x)+2*log1p(exp(-100))) > 1e-55) return 0;
    kernel k = {.P=1};
    if (!laplace(&a,&k) || !isfinite(k.log_norm)) return 0;
    double lw = collapsed_log_weight(0.0, 1.0, 1e18, 20.0, 20.0);
    return fabs(lw - 0.5 * log(20.0)) < 1e-10;
}

EXPORT void collapsed_gibbs(
    const double *D, const double *y, int n, int q, int is_binary,
    const double *log_pi, const double *mu_s, const double *P_s,
    const double *mask_mat, const double *m_vec, int n_comp, int K_eff,
    double weak_theta_var, double b_var, int n_draws, int n_tune,
    unsigned long long seed, double *theta_out, double *M_k_out,
    double *prob_borrow_out) {
    *prob_borrow_out = NAN;
    if (q < 2 || q > QMAX || n_comp < 1) return;
    const int h = q - 1;
    double B[QMAX*QMAX], d[QMAX], bd[QMAX], bc[QMAX];
    double *wt = malloc(sizeof(double) * n_comp);
    double prob = 0;
    for (int k = 0; k < K_eff; ++k) M_k_out[k] = 0;
    rng_t rng;
    rng_seed(&rng, (uint64_t)seed);

    if (is_binary) {
        logistic a = {D,y,n,q,1/weak_theta_var,1/b_var,0};
        binary_imh(a,&rng,n_comp,log_pi,mu_s,P_s,mask_mat,m_vec,K_eff,
                   n_draws,n_tune,theta_out,M_k_out,prob_borrow_out);
        free(wt);
        return;
    }

    double *DtD = (double *)malloc(sizeof(double) * q * q);
    double *Dty = (double *)malloc(sizeof(double) * q);
    if (!DtD || !Dty) {
        free(wt); free(DtD); free(Dty); return;
    }
    for (int a = 0; a < q; a++) {
        Dty[a] = 0.0;
        for (int b = 0; b < q; b++) DtD[a * q + b] = 0.0;
    }
    for (int i = 0; i < n; i++) {
        const double *Di = D + (size_t)i * q;
        for (int a = 0; a < q; a++) {
            Dty[a] += Di[a] * y[i];
            double dia = Di[a];
            for (int b = 0; b < q; b++) DtD[a * q + b] += dia * Di[b];
        }
    }

    /* Working scratch. */
    double Lam[QMAX * QMAX], L[QMAX * QMAX];
    double rhs[QMAX], phi[QMAX], zvec[QMAX], noise[QMAX], tmp[QMAX];

    if (!wt) goto cleanup;
    /* Initialise phi by ridge-regularised least squares on the working response.
     * A0 = DtD + I; rhs0 = D' yw, yw = y. */
    {
        double A0[QMAX * QMAX]={0}, rhs0[QMAX];
        for (int a = 0; a < q; a++) {
            for (int b = 0; b < q; b++) A0[a * q + b] = DtD[a * q + b];
            A0[a * q + a] += 1.0;
            rhs0[a] = 0.0;
        }
        for (int i = 0; i < n; i++) {
            const double *Di = D + (size_t)i * q;
            double yw = y[i];
            for (int a = 0; a < q; a++) rhs0[a] += Di[a] * yw;
        }
        if (chol(A0, L, q) != 0) {
            /* fall back: heavier ridge */
            for (int a = 0; a < q; a++) A0[a * q + a] += 10.0;
            chol(A0, L, q);
        }
        chol_solve(L, rhs0, phi, tmp, q);
    }

    /* sigma init: residual RMS. */
    double sigma;
    {
        double ssr = 0.0;
        for (int i = 0; i < n; i++) {
            const double *Di = D + (size_t)i * q;
            double dp = 0.0;
            for (int a = 0; a < q; a++) dp += Di[a] * phi[a];
            double rr = y[i] - dp;
            ssr += rr * rr;
        }
        int denom = (n - q) > 1 ? (n - q) : 1;
        sigma = sqrt(ssr / denom);
        if (sigma < 1e-2) sigma = 1e-2;
    }

    double step_sig = 0.2, acc_sig = 0, tot = 0;
    int total = n_tune + n_draws;
    for (int it = 0; it < total; it++) {
        /* ---- phi update (Gaussian block) ---- */
        {
            double inv_s2 = 1.0 / (sigma * sigma);
            for (int a = 0; a < q; a++) {
                rhs[a] = Dty[a] * inv_s2;
                for (int b = 0; b < q; b++) Lam[a * q + b] = DtD[a * q + b] * inv_s2;
            }
        }

        /* Integrate out treatment and covariates with a single factorization. */
        for (int j = 0; j < h; ++j) {
            d[j] = Lam[(j+1)*q];
            for (int k = 0; k < h; ++k) B[j*h+k] = Lam[(j+1)*q+k+1];
            B[j*h+j] += 1.0 / (j == 0 ? weak_theta_var : b_var);
        }
        if (chol(B, L, h)) goto cleanup;
        chol_solve(L, d, bd, tmp, h);
        chol_solve(L, rhs+1, bc, tmp, h);
        double Q = Lam[0], r = rhs[0];
        for (int j = 0; j < h; ++j) {
            Q -= d[j]*bd[j];
            r -= d[j]*bc[j];
        }
        Q = fmax(Q, 1e-12);
        double peak = -INFINITY, sum = 0;
        for (int s = 0; s < n_comp; ++s) {
            wt[s] = collapsed_log_weight(log_pi[s], mu_s[s], P_s[s], Q, r);
            peak = fmax(peak, wt[s]);
        }
        for (int s = 0; s < n_comp; ++s) sum += (wt[s] = exp(wt[s]-peak));
        for (int s = 0; s < n_comp; ++s) wt[s] /= sum;
        double u = rng_uniform(&rng);
        int idx = 0;
        while (idx < n_comp-1 && u > wt[idx]) u -= wt[idx++];
        double p = P_s[idx];
        phi[0] = (r+p*mu_s[idx])/(Q+p) + rng_normal(&rng)/sqrt(Q+p);
        for (int j = 0; j < h; ++j) zvec[j] = rng_normal(&rng);
        bwd_solve(L, zvec, noise, h);
        for (int j = 0; j < h; ++j) phi[j+1] = bc[j]-bd[j]*phi[0]+noise[j];

        /* ---- sigma update (continuous), MH on log sigma ---- */
        if (!is_binary) {
            double ssr = 0.0;
            for (int i = 0; i < n; i++) {
                const double *Di = D + (size_t)i * q;
                double dp = 0.0;
                for (int a = 0; a < q; a++) dp += Di[a] * phi[a];
                double rr = y[i] - dp;
                ssr += rr * rr;
            }
            double ls = log(sigma);
            double lp = -n * ls - 0.5 * ssr / (sigma * sigma)
                        - 0.125 * sigma * sigma + ls;
            double ls_p = ls + step_sig * rng_normal(&rng);
            double sp = exp(ls_p);
            double lp_p = -n * ls_p - 0.5 * ssr / (sp * sp)
                          - 0.125 * sp * sp + ls_p;
            if (log(rng_uniform(&rng) + 1e-300) < lp_p - lp) {
                sigma = sp;
                if (it < n_tune) acc_sig += 1.0;
            }
        }

        /* ---- adapt during warmup ---- */
        if (it < n_tune) {
            tot += 1.0;
            if ((it + 1) % 50 == 0 && tot > 0.0) {
                if (!is_binary) {
                    double ar = acc_sig / tot;
                    step_sig *= (ar > 0.4) ? 1.15 : ((ar < 0.25) ? 0.85 : 1.0);
                }
                acc_sig = 0;
                tot = 0.0;
            }
        } else {
            int i_store = it - n_tune;
            theta_out[i_store] = phi[1];

            double p_nonempty = 0.0;
            for (int s = 1; s < n_comp; ++s) p_nonempty += wt[s];
            prob += p_nonempty;
            for (int k = 0; k < K_eff; ++k) {
                double inc = 0;
                for (int s = 0; s < n_comp; ++s) inc += wt[s]*mask_mat[s*K_eff+k];
                M_k_out[k] += m_vec[k]*inc;
            }
        }
    }
    for (int k = 0; k < K_eff; ++k) M_k_out[k] /= n_draws;
    *prob_borrow_out = prob / n_draws;
cleanup:
    free(wt);
    free(DtD); free(Dty);
}
