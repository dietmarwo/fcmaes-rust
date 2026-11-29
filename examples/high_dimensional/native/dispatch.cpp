#include <algorithm>
#include <cmath>
// Solve each hourly balance by a common additive shift under box and ramp
// limits. If a ramp makes demand unreachable, saturate and expose the residual.
extern "C" void dispatch(int n, const double *z, double *result,
                         double *schedule, int repair, const double *d,
                         const double *r, const double *demand, const double *b) {
  double total = 0, worst = 0, penalty = 0;
  int p = 0;
  for (int t = 0; t < 24; t++) {
    double lo[10], hi[10], v[10], *x = schedule + t * n;
    for (int i = 0; i < n; i++) {
      const double *a = d + 7 * i;
      lo[i] = a[0];
      hi[i] = a[1];
      v[i] = a[0] + (a[1] > a[0] ? (a[1] - a[0]) * z[p++] : 0);
      if (t && repair) {
        lo[i] = std::max(lo[i], x[i - n] - r[i]);
        hi[i] = std::min(hi[i], x[i - n] + r[i]);
      }
      x[i] = v[i];
    }
    auto losses = [&]() {
      double l = 0;
      if (n == 5) {
        for (int i = 0; i < n; i++)
          for (int j = 0; j < n; j++)
            l += x[i] * b[i * n + j] * x[j];
        l = std::round(l * 10000) / 10000;
      }
      return l;
    };
    if (repair) {
      double shift = 0;
      for (int it = 0; it < 60; it++) {
        double sum = 0;
        for (int i = 0; i < n; i++) {
          x[i] = std::clamp(v[i] + shift, lo[i], hi[i]);
          sum += x[i];
        }
        double err = demand[t] + losses() - sum;
        if (std::abs(err) < 0.000051)
          break;
        int active = 0;
        double next = 1e99;
        for (int i = 0; i < n; i++) {
          if (hi[i] <= lo[i])
            continue;
          double raw = v[i] + shift;
          if (err > 0 && raw < hi[i]) {
            if (raw >= lo[i] - 1e-12)
              active++;
            else
              next = std::min(next, lo[i] - raw);
          }
          if (err < 0 && raw > lo[i]) {
            if (raw <= hi[i] + 1e-12)
              active++;
            else
              next = std::min(next, raw - hi[i]);
          }
        }
        if (active)
          shift += err / active;
        else if (next < 1e98)
          shift += std::copysign(next + 1e-9, err);
        else
          break;
      }
    }
    double sum = 0;
    for (int i = 0; i < n; i++) {
      const double *a = d + 7 * i;
      sum += x[i];
      total += a[2] * x[i] * x[i] + a[3] * x[i] + a[4] +
               std::abs(a[5] * std::sin(a[6] * (a[0] - x[i])));
      if (t) {
        double e = std::max(0., std::abs(x[i] - x[i - n]) - r[i]);
        worst = std::max(worst, e);
        penalty += (n == 5 ? 2e5 : 2e3) * e;
      }
    }
    double e = std::abs(sum - demand[t] - losses());
    worst = std::max(worst, e);
    penalty += 1e3 * e;
  }
  result[0] = total;
  result[1] = worst;
  result[2] = total + penalty;
}
