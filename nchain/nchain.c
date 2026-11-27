/* nchain.c — ideal n-arm pendulum (a chain of n point masses on n massless rigid rods, frictionless hinges, uniform
   gravity), double precision, classical 4th-order Runge-Kutta with a fixed step. Many independent pendulums in parallel (GCD).
   n = 2 with equal masses and lengths is exactly the EP05 double pendulum (sim/dp in computed-curiosity-ep05).

   Model. Arm k (k = 0 .. n-1, from the pivot down) has length l_k; point mass m_k sits at its lower end. Angles th_k from the
   downward vertical, counter-clockwise positive. With mu_ij = sum_{k >= max(i,j)} m_k (the mass hanging below both joints):
     sum_j mu_ij l_i l_j [ cos(th_i - th_j) th_j'' + sin(th_i - th_j) w_j^2 ] + g mu_ii l_i sin th_i = 0      (i = 0 .. n-1)
   i.e. M(th) th'' = b(th, w) with the symmetric positive-definite mass matrix M_ij = mu_ij l_i l_j cos(th_i - th_j); solved by
   Cholesky every right-hand-side evaluation. Energy E = 1/2 sum_ij M_ij w_i w_j + g sum_i mu_ii l_i (1 - cos th_i).

   Parameters (env): NC_N = n arms (1..64), NC_L = comma list of n lengths (m), NC_M = comma list of n masses (kg),
   NC_G = 9.81. State per pendulum: th_0..th_{n-1}, w_0..w_{n-1} (rad, rad/s), 2n doubles.

   Modes (raw little-endian files):
     nchain fan   in.f64 P T dt every ang.u16|- dist.f32|- cross.f64 energy.f64
         P pendulums (row 0 = the reference). Every `every` steps: wrapped angles as uint16 (65536 = 2 pi) [frames][P][n]
         and the distance of each tip (lowest mass) from pendulum 0's tip [frames][P] (float32). cross = [P][NTHR] first
         time the tip is farther than THR[k] m from pendulum 0's tip (-1 = never). energy = per pendulum max |E(t)-E(0)| (J/kg).
     nchain pairs in.f64 P T dt out.f64
         in = 2P states (pair i = rows 2i, 2i+1); out = [P][NTHR] first time the two tips are farther apart than THR[k] m
         (with NC_STOP=k the pair stops after the first k thresholds; later ones stay -1).
     nchain lyap  in.f64 P T dt d0 tau out.f64
         Benettin: shadow orbit at distance d0 in (th, w * sqrt(Lref/g)), Lref = total length, renormalised every tau s;
         out = [P][3]: lambda (1/s) over T, over the second half, over the last quarter.
     nchain tips  in.f64 P T dt every out.f32
         positions of every joint (x, y; y up, pivot at 0) every `every` steps: [frames][P][n][2] float32. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dispatch/dispatch.h>

#define NMAX 64
#define NTHR 5
static const double THR[NTHR] = {0.01, 0.1, 0.2, 0.5, 1.0};
static int NA = 2, NSTOP = NTHR;   /* pairs: stop once the first NSTOP thresholds are crossed (env NC_STOP, default all) */
static double G = 9.81, LEN[NMAX], MASS[NMAX], MU[NMAX][NMAX], LTOT = 0;

static void rhs(const double *s, double *d) {
  const int n = NA; double sn[NMAX], cs[NMAX], A[NMAX][NMAX], b[NMAX];
  for (int i = 0; i < n; i++) { sn[i] = sin(s[i]); cs[i] = cos(s[i]); }
  for (int i = 0; i < n; i++) {
    double bi = -G * MU[i][i] * LEN[i] * sn[i];
    for (int j = 0; j < n; j++) {
      double cij = cs[i] * cs[j] + sn[i] * sn[j], sij = sn[i] * cs[j] - cs[i] * sn[j], k = MU[i][j] * LEN[i] * LEN[j];
      A[i][j] = k * cij; bi -= k * sij * s[n + j] * s[n + j];
    }
    b[i] = bi;
  }
  /* Cholesky A = L L^T in place (lower triangle) */
  for (int j = 0; j < n; j++) {
    double v = A[j][j]; for (int k = 0; k < j; k++) v -= A[j][k] * A[j][k];
    v = sqrt(v); A[j][j] = v;
    for (int i = j + 1; i < n; i++) { double u = A[i][j]; for (int k = 0; k < j; k++) u -= A[i][k] * A[j][k]; A[i][j] = u / v; }
  }
  for (int i = 0; i < n; i++) { double u = b[i]; for (int k = 0; k < i; k++) u -= A[i][k] * b[k]; b[i] = u / A[i][i]; }
  for (int i = n - 1; i >= 0; i--) { double u = b[i]; for (int k = i + 1; k < n; k++) u -= A[k][i] * b[k]; b[i] = u / A[i][i]; }
  for (int i = 0; i < n; i++) { d[i] = s[n + i]; d[n + i] = b[i]; }
}

static void rk4(double *s, double h) {
  const int m = 2 * NA; double k1[2 * NMAX], k2[2 * NMAX], k3[2 * NMAX], k4[2 * NMAX], t[2 * NMAX];
  rhs(s, k1); for (int i = 0; i < m; i++) t[i] = s[i] + 0.5 * h * k1[i];
  rhs(t, k2); for (int i = 0; i < m; i++) t[i] = s[i] + 0.5 * h * k2[i];
  rhs(t, k3); for (int i = 0; i < m; i++) t[i] = s[i] + h * k3[i];
  rhs(t, k4); for (int i = 0; i < m; i++) s[i] += h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
}

static double energy(const double *s) {   /* J (with the masses as given) */
  const int n = NA; double T = 0, V = 0;
  for (int i = 0; i < n; i++) {
    V += G * MU[i][i] * LEN[i] * (1 - cos(s[i]));
    for (int j = 0; j < n; j++) T += 0.5 * MU[i][j] * LEN[i] * LEN[j] * cos(s[i] - s[j]) * s[n + i] * s[n + j];
  }
  return T + V;
}
static void tip(const double *s, double *x, double *y) {
  double a = 0, b = 0; for (int i = 0; i < NA; i++) { a += LEN[i] * sin(s[i]); b -= LEN[i] * cos(s[i]); } *x = a; *y = b;
}

static double *readf64(const char *p, size_t n) {
  FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  double *a = malloc(n * sizeof(double)); if (fread(a, sizeof(double), n, f) != n) { fprintf(stderr, "short read %s\n", p); exit(1); }
  fclose(f); return a;
}
static void writef(const char *p, const void *a, size_t sz, size_t n) {
  if (!strcmp(p, "-")) return; FILE *f = fopen(p, "wb"); if (!f) { perror(p); exit(1); } fwrite(a, sz, n, f); fclose(f);
}
static void parse_list(const char *v, double *out, int n, double dflt) {
  for (int i = 0; i < n; i++) out[i] = dflt; if (!v) return;
  char *buf = strdup(v), *tok = strtok(buf, ","); int i = 0;
  while (tok && i < n) { out[i++] = atof(tok); tok = strtok(NULL, ","); }
  if (i != n) { fprintf(stderr, "list has %d values, need %d\n", i, n); exit(2); } free(buf);
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "see header\n"); return 2; }
  const char *e = getenv("NC_N"); NA = e ? atoi(e) : 2; if (NA < 1 || NA > NMAX) { fprintf(stderr, "bad NC_N\n"); return 2; }
  e = getenv("NC_G"); G = e ? atof(e) : 9.81;
  e = getenv("NC_STOP"); NSTOP = e ? atoi(e) : NTHR; if (NSTOP < 1 || NSTOP > NTHR) NSTOP = NTHR;
  parse_list(getenv("NC_L"), LEN, NA, 1.0); parse_list(getenv("NC_M"), MASS, NA, 1.0);
  for (int i = 0; i < NA; i++) { LTOT += LEN[i]; for (int j = 0; j < NA; j++) { int m = i > j ? i : j; double u = 0; for (int k = m; k < NA; k++) u += MASS[k]; MU[i][j] = u; } }
  const int n = NA, m = 2 * NA; const char *mode = argv[1];
  dispatch_queue_t q = dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0);
  if (!strcmp(mode, "fan")) {
    const char *in = argv[2]; long P = atol(argv[3]); double T = atof(argv[4]), dt = atof(argv[5]); long every = atol(argv[6]);
    long nsteps = (long)llround(T / dt), nfr = nsteps / every + 1;
    double *s0 = readf64(in, (size_t)m * P);
    /* reference tip at every step */
    double *ref = malloc(sizeof(double) * 2 * (nsteps + 1));
    { double s[2 * NMAX]; memcpy(s, s0, sizeof(double) * m);
      for (long k = 0; k <= nsteps; k++) { tip(s, &ref[2 * k], &ref[2 * k + 1]); if (k < nsteps) rk4(s, dt); } }
    int want_ang = strcmp(argv[7], "-") != 0, want_dist = strcmp(argv[8], "-") != 0;
    unsigned short *ang = want_ang ? malloc(sizeof(unsigned short) * (size_t)n * P * nfr) : NULL;
    float *dist = want_dist ? malloc(sizeof(float) * (size_t)P * nfr) : NULL;
    double *cross = malloc(sizeof(double) * NTHR * P), *ed = calloc(P, sizeof(double));
    dispatch_apply((size_t)P, q, ^(size_t i) {
      double s[2 * NMAX]; memcpy(s, s0 + (size_t)m * i, sizeof(double) * m); double e0 = energy(s), md = 0;
      double *c = cross + NTHR * i; for (int k = 0; k < NTHR; k++) c[k] = -1;
      for (long k = 0; k <= nsteps; k++) {
        double x, y; tip(s, &x, &y); double d = hypot(x - ref[2 * k], y - ref[2 * k + 1]);
        for (int j = 0; j < NTHR; j++) if (c[j] < 0 && d > THR[j]) c[j] = k * dt;
        if (k % every == 0) { long f = k / every;
          if (ang) for (int a = 0; a < n; a++) { double u = fmod(s[a], 2 * M_PI); if (u < 0) u += 2 * M_PI; long v = lround(u / (2 * M_PI) * 65536.0) & 65535; ang[((size_t)f * P + i) * n + a] = (unsigned short)v; }
          if (dist) dist[(size_t)f * P + i] = (float)d;
          double de = fabs(energy(s) - e0); if (de > md) md = de; }
        if (k < nsteps) rk4(s, dt);
      }
      ed[i] = md;
    });
    writef(argv[7], ang, sizeof(unsigned short), (size_t)n * P * nfr); writef(argv[8], dist, sizeof(float), (size_t)P * nfr);
    writef(argv[9], cross, sizeof(double), NTHR * P); writef(argv[10], ed, sizeof(double), P);
    printf("fan n=%d P=%ld frames=%ld\n", n, P, nfr);
  } else if (!strcmp(mode, "pairs")) {
    const char *in = argv[2]; long P = atol(argv[3]); double T = atof(argv[4]), dt = atof(argv[5]);
    long nsteps = (long)llround(T / dt);
    double *s0 = readf64(in, (size_t)2 * m * P); double *out = malloc(sizeof(double) * NTHR * P);
    dispatch_apply((size_t)P, q, ^(size_t i) {
      double a[2 * NMAX], b[2 * NMAX]; memcpy(a, s0 + (size_t)2 * m * i, sizeof(double) * m); memcpy(b, s0 + (size_t)2 * m * i + m, sizeof(double) * m);
      double *o = out + NTHR * i; for (int k = 0; k < NTHR; k++) o[k] = -1; int left = NSTOP;
      for (long k = 0; k <= nsteps && left; k++) {
        double xa, ya, xb, yb; tip(a, &xa, &ya); tip(b, &xb, &yb); double d = hypot(xa - xb, ya - yb);
        for (int j = 0; j < NTHR; j++) if (o[j] < 0 && d > THR[j]) { o[j] = k * dt; if (j < NSTOP) left--; }
        if (k < nsteps) { rk4(a, dt); rk4(b, dt); }
      }
    });
    writef(argv[6], out, sizeof(double), NTHR * P); printf("pairs n=%d P=%ld\n", n, P);
  } else if (!strcmp(mode, "lyap")) {
    const char *in = argv[2]; long P = atol(argv[3]); double T = atof(argv[4]), dt = atof(argv[5]), d0 = atof(argv[6]), tau = atof(argv[7]);
    long nsteps = (long)llround(T / dt), rn = (long)llround(tau / dt); double sc = sqrt(LTOT / G);
    double *s0 = readf64(in, (size_t)m * P); double *out = malloc(sizeof(double) * 3 * P);
    dispatch_apply((size_t)P, q, ^(size_t i) {
      double a[2 * NMAX], b[2 * NMAX], dv[2 * NMAX]; memcpy(a, s0 + (size_t)m * i, sizeof(double) * m);
      double u0 = d0 / sqrt((double)m);
      for (int k = 0; k < n; k++) { b[k] = a[k] + u0; b[n + k] = a[n + k] + u0 / sc; }
      double sum = 0, s2 = 0, s4 = 0;
      for (long k = 1; k <= nsteps; k++) {
        rk4(a, dt); rk4(b, dt);
        if (k % rn == 0) {
          double d2 = 0; for (int j = 0; j < n; j++) { dv[j] = b[j] - a[j]; dv[n + j] = (b[n + j] - a[n + j]) * sc; }
          for (int j = 0; j < m; j++) d2 += dv[j] * dv[j];
          double d = sqrt(d2), l = log(d / d0); sum += l; if (k > nsteps / 2) s2 += l; if (k > 3 * nsteps / 4) s4 += l;
          for (int j = 0; j < n; j++) { b[j] = a[j] + dv[j] * d0 / d; b[n + j] = a[n + j] + dv[n + j] / sc * d0 / d; }
        }
      }
      out[3 * i] = sum / T; out[3 * i + 1] = s2 / (T / 2); out[3 * i + 2] = s4 / (T / 4);
    });
    writef(argv[8], out, sizeof(double), 3 * P); printf("lyap n=%d P=%ld\n", n, P);
  } else if (!strcmp(mode, "tips")) {
    const char *in = argv[2]; long P = atol(argv[3]); double T = atof(argv[4]), dt = atof(argv[5]); long every = atol(argv[6]);
    long nsteps = (long)llround(T / dt), nfr = nsteps / every + 1;
    double *s0 = readf64(in, (size_t)m * P); float *out = malloc(sizeof(float) * 2 * n * P * nfr);
    dispatch_apply((size_t)P, q, ^(size_t i) {
      double s[2 * NMAX]; memcpy(s, s0 + (size_t)m * i, sizeof(double) * m);
      for (long k = 0; k <= nsteps; k++) {
        if (k % every == 0) { long f = k / every; double x = 0, y = 0;
          for (int a = 0; a < n; a++) { x += LEN[a] * sin(s[a]); y -= LEN[a] * cos(s[a]); float *o = out + (((size_t)f * P + i) * n + a) * 2; o[0] = (float)x; o[1] = (float)y; } }
        if (k < nsteps) rk4(s, dt);
      }
    });
    writef(argv[7], out, sizeof(float), (size_t)2 * n * P * nfr); printf("tips n=%d P=%ld frames=%ld\n", n, P, nfr);
  } else { fprintf(stderr, "unknown mode %s\n", mode); return 2; }
  return 0;
}
