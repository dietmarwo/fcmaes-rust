#include <algorithm>
#include <cmath>
#include <cstring>
#include <mujoco/mujoco.h>
extern "C" void action(const double *obs, const double *w, int nu, int no,
                       const double *range, double *dst) {
  for (int i = 0; i < nu; i++) {
    double v = 0;
    for (int j = 0; j < no; j++)
      v += obs[j] * w[i * no + j];
    dst[i] = std::clamp(v, range[2 * i], range[2 * i + 1]);
  }
}
extern "C" double rollout(const mjModel *m, mjData *d, const double *w, int ant,
                          int horizon) {
  double ob[376], a[17];
  int torso = mj_name2id(m, mjOBJ_BODY, "torso");
  auto position = [&]() {
    if (ant)
      return d->xpos[3 * torso];
    double x = 0, mass = 0;
    for (int i = 0; i < m->nbody; i++) {
      x += m->body_mass[i] * d->xipos[3 * i];
      mass += m->body_mass[i];
    }
    return x / mass;
  };
  double total = 0;
  for (int t = 0; t < horizon; t++) {
    int k = 0;
    auto copy = [&](const double *p, int n) {
      std::memcpy(ob + k, p, n * sizeof(double));
      k += n;
    };
    copy(d->qpos + 2, m->nq - 2);
    copy(d->qvel, m->nv);
    if (ant) {
      for (int j = 0; j < m->nbody * 6; j++)
        ob[k++] = std::clamp(d->cfrc_ext[j], -1., 1.);
    } else {
      copy(d->cinert, m->nbody * 10);
      copy(d->cvel, m->nbody * 6);
      copy(d->qfrc_actuator, m->nv);
      copy(d->cfrc_ext, m->nbody * 6);
    }
    action(ob, w, m->nu, k, m->actuator_ctrlrange, a);
    double prev = position(), control = 0;
    for (int i = 0; i < m->nu; i++) {
      d->ctrl[i] = a[i];
      control += a[i] * a[i];
    }
    for (int k = 0; k < 5; k++)
      mj_step(m, d);
    mj_rnePostConstraint(m, d);
    double rew =
        (ant ? 1. : 1.25) * (position() - prev) / (5 * m->opt.timestep) +
        (ant ? 1. : 5.) - (ant ? .5 : .1) * control;
    if (ant) {
      double cost = 0;
      for (int j = 0; j < m->nbody * 6; j++) {
        double v = std::clamp(d->cfrc_ext[j], -1., 1.);
        cost += v * v;
      }
      rew -= .0005 * cost;
    }
    total += rew;
    if (ant ? (d->qpos[2] < .2 || d->qpos[2] > 1.)
            : (d->qpos[2] <= 1. || d->qpos[2] >= 2.))
      break;
  }
  return total;
}
