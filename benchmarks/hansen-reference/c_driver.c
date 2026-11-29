/* Driver of unmodified c-cmaes 4450d3d for comparison with the Rust port.
 *
 * Build against a c-cmaes checkout (see README.md):
 *   cc -O2 -ffp-contract=off -I SRC c_driver.c SRC/cmaes.c \
 *      SRC/boundary_transformation.c -lm -o c_driver
 * Arguments and output match crates/fcmaes-core/examples/hansen_reference_trace.rs.
 * The eigendecomposition time gate is set to 1 (generation rule only), the
 * guess is clamped into the box as the port does, and stop reasons map to the
 * port's codes in the order c-cmaes reports them. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "cmaes_interface.h"
#include "boundary_transformation.h"

static int FN;
static double fval(const double *x, int n) {
  double s = 0; int i;
  switch (FN) {
  case 0: for (i = 0; i < n; ++i) s += (x[i]-0.3)*(x[i]-0.3); return s;
  case 1: for (i = 0; i < n; ++i) s += pow(1e6, n > 1 ? (double)i/(n-1) : 0) * x[i]*x[i]; return s;
  case 2: for (i = 0; i + 1 < n; ++i) s += 100*(x[i+1]-x[i]*x[i])*(x[i+1]-x[i]*x[i]) + (1-x[i])*(1-x[i]); return s;
  case 3: s = 10.0*n; for (i = 0; i < n; ++i) s += x[i]*x[i] - 10*cos(2*M_PI*x[i]); return s;
  case 4: for (i = 0; i < n; ++i) s += (x[i]-4)*(x[i]-4); return s; /* optimum beyond the box */
  case 5: for (i = 0; i < n; ++i) s += x[i]*x[i]; return floor(4*s); /* plateaus and ties */
  case 6: for (i = 0; i < n; ++i) s += x[i]; return s;
  case 7: for (i = 0; i < n; ++i) s += pow(1e14, n > 1 ? (double)i/(n-1) : 0) * x[i]*x[i]; return s;
  case 8: for (i = 0; i < n; ++i) s += (x[i]-1e6)*(x[i]-1e6); return 1e30*s;
  }
  return 0;
}

int main(int argc, char **argv) {
  int n = atoi(argv[1]), lambda = atoi(argv[2]), mu = atoi(argv[3]);
  long seed = atol(argv[4]); FN = atoi(argv[5]); int mode = atoi(argv[6]);
  double lb = atof(argv[7]), ub = atof(argv[8]), x0 = atof(argv[9]), sg = atof(argv[10]);
  double maxevals = atof(argv[11]); int gap = atoi(argv[12]);
  /* mode 0: unbounded; 1: box [lb,ub] in raw units; 2: box mapped from [-1,1] */
  double *xs = calloc(n, sizeof(double)), *sd = calloc(n, sizeof(double));
  double *y = calloc(n, sizeof(double)), *phys = calloc(n, sizeof(double));
  double blo = mode == 2 ? -1 : lb, bhi = mode == 2 ? 1 : ub;
  cmaes_boundary_transformation_t bt;
  int i, k;
  if (mode) cmaes_boundary_transformation_init(&bt, &blo, &bhi, 1);
  for (i = 0; i < n; ++i) {
    double v = x0 + 0.01 * i;
    if (mode) { if (v < lb) v = lb; if (v > ub) v = ub; } /* the port clamps the guess */
    sd[i] = sg * (1 + 0.1 * (i % 3));
    if (mode == 2) v = 2*(v - 0.5*(lb+ub))/(ub-lb);
    xs[i] = v;
  }
  if (mode) { double *pre = calloc(n, sizeof(double)); cmaes_boundary_transformation_inverse(&bt, xs, pre, n); memcpy(xs, pre, n*sizeof(double)); free(pre); }
  cmaes_t evo;
  cmaes_init_para(&evo, n, xs, sd, seed, lambda, "non");
  if (mu > 0) evo.sp.mu = mu;
  evo.sp.updateCmode.maxtime = 1.0;  /* generation rule only */
  if (gap >= 0) evo.sp.updateCmode.modulo = gap;
  double *fit = cmaes_init_final(&evo);
  if (gap >= 0) evo.sp.updateCmode.modulo = gap;
  if (maxevals > 0) evo.sp.stopMaxFunEvals = maxevals;
  int lam = (int)evo.sp.lambda;
  const char *why;
  while (!(why = cmaes_TestForTermination(&evo))) {
    double *const *pop = cmaes_SamplePopulation(&evo);
    double fmin = 1e300, sum = 0, first[3] = {0,0,0};
    for (k = 0; k < lam; ++k) {
      if (mode) cmaes_boundary_transformation(&bt, pop[k], y, n); else memcpy(y, pop[k], n*sizeof(double));
      for (i = 0; i < n; ++i) {
        phys[i] = mode == 2 ? lb + (0.5*(y[i]+1))*(ub-lb) : y[i];
        if (mode) { if (phys[i] < lb) phys[i] = lb; if (phys[i] > ub) phys[i] = ub; }
        sum += phys[i];
        if (k == 0 && i < 3) first[i] = phys[i];
      }
      fit[k] = fval(phys, n);
      if (fit[k] < fmin) fmin = fit[k];
    }
    cmaes_UpdateDistribution(&evo, fit);
    printf("%.0f %.17g %.17g %.17g %.17g %.17g\n", evo.gen, fmin, sum, first[0], first[1], first[2]);
  }
  int code = 0;
  if (strstr(why, "Fitness:") == why) code = 1;
  else if (strncmp(why, "TolFun:", 7) == 0) code = 4;
  else if (strncmp(why, "TolFunHist:", 11) == 0) code = 5;
  else if (strncmp(why, "TolX:", 5) == 0) code = 2;
  else if (strncmp(why, "TolUpX:", 7) == 0) code = 3;
  else if (strncmp(why, "ConditionNumber:", 16) == 0) code = 6;
  else if (strncmp(why, "NoEffect", 8) == 0) code = 2;
  printf("end %.0f %d\n", evo.countevals, code);
  return 0;
}
