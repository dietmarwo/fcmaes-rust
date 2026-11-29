#include <algorithm>
#include <cmath>
extern "C" void eval_mopta(const double *z, double *out, const double *xl,
                           const double *xu, const double *fix,
                           const double *mass, const double *gu,
                           const double *sign, const int *ids,
                           const double *weights, const double *betas,
                           const double *coefs, const int *map,
                           const double *spec, const int *keyi,
                           const double *keyv, int nk, double *dist) {
  double x[124], f = 0;
  for (int i = 0; i < 124; i++) {
    x[i] = xl[i] + z[i] * (xu[i] - xl[i]);
    f += mass[i] * x[i];
  }
  out[0] = f;
  auto get = [&](int k) { return k > 0 ? x[k - 1] : fix[-k - 1]; };
  for (int i = 0; i < nk; i++)
    dist[i] = std::pow(std::abs(get(keyi[i]) - keyv[i]), 1.9);
  for (int g = 0; g < 68; g++, spec += 4) {
    int d = (int)spec[0], n = (int)spec[1];
    double h[1024] = {}, v = *betas++;
    for (int k = 0; k < d; k++, ids += n) {
      double w = *weights++;
      v += *betas++ * get(*map++);
      if (w == 0)
        continue;
      for (int j = 0; j < n; j++)
        h[j] += w * dist[ids[j]];
    }
    for (int j = 0; j < n; j++)
      v += *coefs++ * std::exp(-h[j]);
    if (spec[2])
      v = std::exp(v) + spec[3];
    out[g + 1] = (sign[g] * v - gu[g]) / std::abs(gu[g]);
  }
}
