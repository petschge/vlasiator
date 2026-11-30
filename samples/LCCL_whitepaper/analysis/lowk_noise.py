#!/usr/bin/env python3
"""Is the broadband power at low k in E_x the electrostatic field of charge-density noise?

Reads a periodic 1D run (bulk.*.vlsv) with fg_e (or vg_e_vol), electron/vg_rho and proton/vg_rho and compares
  (1) the noise level of |E_x(k, w)|^2, the median over a frequency band at each k, with
  (2) the same for the field that Gauss's law gives for the charge noise, E = rho_k / (i eps0 K),
      K = sin(k dx)/dx being the centred divergence used by the Gauss's law correction.
If the strip is charge noise turned into field by Gauss's law, (1)/(2) is about 1 and both fall as k^-2
when the charge noise is white in x. It also prints the step-to-step scatter of the total electron and proton
numbers. Windows: Hamming in time only (the domain is periodic, so no spatial window is needed).

Usage: python3 lowk_noise.py RUN_DIR [--band 2 8] [--decimate N] [--fields fg|vg] [--nk 30] [--ion-name proton]
Writes lowk_noise.png and lowk_noise.txt in RUN_DIR.
"""
import argparse, glob, os, sys
import numpy as np
try:
    import analysator as pt
except ImportError:
    import pytools as pt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

E_CH, EPS0, ME, KB = 1.602176634e-19, 8.8541878128e-12, 9.1093837015e-31, 1.380649e-23

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("dirname")
ap.add_argument("--band", nargs=2, type=float, default=[2., 8.], metavar=("WLO", "WHI"),
                help="frequency band in units of w_pe for the noise level (median over the band; default 2 8)")
ap.add_argument("--decimate", type=int, default=1, help="read every N-th output (default 1)")
ap.add_argument("--fields", choices=["fg", "vg"], default="fg", help="fg_e or vg_e_vol (default fg)")
ap.add_argument("--nk", type=int, default=30, help="number of smallest nonzero k bins to report (default 30)")
ap.add_argument("--window-shape", choices=["hamming", "hann", "blackman", "blackmanharris"], default="hamming",
                help="time window (default hamming); the others go to zero at the ends and suppress leakage")
ap.add_argument("--detrend", choices=["none", "mean", "linear"], default="none",
                help="remove each cell's time mean or linear trend before the FFT (default none)")
ap.add_argument("--ion-name", default="proton", help="name of the ion population (default proton; 'ion' in the Landau runs)")
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(args.dirname, "bulk.*.vlsv")))[::args.decimate]
if len(files) < 16:
    sys.exit("too few outputs")
f0 = pt.vlsvfile.VlsvReader(files[0])
cfg = f0.get_config()
nx = int(f0.get_fsgrid_mesh_size()[0])
xmin, xmax = f0.read_parameter("xmin"), f0.read_parameter("xmax")
dx = (xmax - xmin)/nx
dtout = args.decimate*float(cfg["io"]["system_write_t_interval"][0])
Te = None
for sec in cfg:
    if sec.startswith("electron_") and "Temperature" in cfg[sec]:
        Te = float(cfg[sec]["Temperature"][0])

def sorted_cells(f, name):
    cid = f.read_variable("cellid")
    return f.read_variable(name)[np.argsort(cid)].reshape(-1, nx).mean(axis=0)

def ex(f):
    if args.fields == "vg":
        cid = f.read_variable("cellid")
        return f.read_variable("vg_e_vol")[np.argsort(cid)].reshape(-1, nx, 3).mean(axis=0)[:, 0]
    e = f.read_fsgrid_variable("fg_e")
    return e.reshape(nx, -1, 3).mean(axis=1)[:, 0]

nt = len(files)
Ex = np.zeros((nt, nx)); ne = np.zeros((nt, nx)); ni = np.zeros((nt, nx))
for i, fn in enumerate(files):
    f = pt.vlsvfile.VlsvReader(fn)
    Ex[i] = ex(f)
    ne[i] = sorted_cells(f, "electron/vg_rho")
    ni[i] = sorted_cells(f, args.ion_name + "/vg_rho")
    if i % 500 == 0:
        print("read %d/%d" % (i, nt))

n0 = ne.mean()
wpe = np.sqrt(n0*E_CH**2/(EPS0*ME))
lD = np.sqrt(EPS0*KB*Te/(n0*E_CH**2)) if Te else np.nan
rho = E_CH*(ni - ne)

# FFT in x (no window, periodic) and t (chosen window)
if args.window_shape == "hann":
    win = np.hanning(nt)
elif args.window_shape == "blackman":
    win = np.blackman(nt)
elif args.window_shape == "blackmanharris":
    from scipy.signal.windows import blackmanharris
    win = blackmanharris(nt)
else:
    win = np.hamming(nt)
win = win[:, None]
def detrended(v):
    if args.detrend == "none":
        return v - v.mean()
    v = v - v.mean(axis=0)
    if args.detrend == "linear":
        t = np.arange(v.shape[0]) - 0.5*(v.shape[0] - 1)
        v = v - np.outer(t, (t[:, None]*v).sum(axis=0)/(t**2).sum())
    return v
k = 2*np.pi*np.fft.fftfreq(nx, dx)
w = 2*np.pi*np.fft.fftfreq(nt, dtout)
FE = np.fft.fft2(detrended(Ex)*win)
FR = np.fft.fft2(detrended(rho)*win)
K = np.sin(k*dx)/dx
with np.errstate(divide="ignore", invalid="ignore"):
    FG = FR/(1j*EPS0*K[None, :])           # Gauss's-law field of the charge fluctuations
band = (w > args.band[0]*wpe) & (w < args.band[1]*wpe)
if band.sum() < 5:
    sys.exit("frequency band holds fewer than 5 bins; check --band against the Nyquist frequency %.2f w_pe"
             % (np.pi/dtout/wpe))
PE = np.median(np.abs(FE[band])**2, axis=0)
low = (np.abs(w) < 0.2*wpe)
P0 = np.abs(FE[low]).max(axis=0)**2      # strongest power below 0.2 w_pe, at each k
PG = np.median(np.abs(FG[band])**2, axis=0)
PR = np.median(np.abs(FR[band])**2, axis=0)
FRi = np.fft.fft2(detrended(E_CH*ni)*win)
FRe = np.fft.fft2(detrended(E_CH*ne)*win)
PRi = np.median(np.abs(FRi[band])**2, axis=0)
PRe = np.median(np.abs(FRe[band])**2, axis=0)
# accumulated change of each density over the run, as a function of k
Li = np.abs(np.fft.fft(ni[-1] - ni[0]))**2
Le = np.abs(np.fft.fft(ne[-1] - ne[0]))**2

m = np.arange(1, args.nk + 1)
idx = np.concatenate([m, -m])            # +k and -k bins
kk = np.abs(k[m])
pe = 0.5*(PE[m] + PE[-m]); pg = 0.5*(PG[m] + PG[-m]); pr = 0.5*(PR[m] + PR[-m])
pri = 0.5*(PRi[m] + PRi[-m]); pre = 0.5*(PRe[m] + PRe[-m])
li = 0.5*(Li[m] + Li[-m]); le = 0.5*(Le[m] + Le[-m])
def logcorr(a, b):
    a, b = np.log(a + 1e-300), np.log(b + 1e-300)
    return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
slopeE = np.polyfit(np.log(kk), np.log(pe), 1)[0]
slopeG = np.polyfit(np.log(kk), np.log(pg), 1)[0]
slopeR = np.polyfit(np.log(kk), np.log(pr), 1)[0]

# step-to-step scatter of the total particle numbers
Ne, Ni = ne.sum(axis=1), ni.sum(axis=1)
dNe, dNi = np.diff(Ne)/Ne[0], np.diff(Ni)/Ni[0]
def lag1(a):
    a = a - a.mean()
    return np.dot(a[1:], a[:-1])/np.dot(a, a) if np.dot(a, a) > 0 else np.nan

lines = ["# %s, %d outputs every %.4g s (w_pe dt_out = %.4g), band %.2f-%.2f w_pe, fields %s" %
         (args.dirname, nt, dtout, wpe*dtout, args.band[0], args.band[1], args.fields),
         "# slopes of the noise power versus k over the %d smallest k: E_x %.2f, Gauss field of the charge %.2f, "
         "charge %.2f (white charge noise: -2, -2, 0)" % (args.nk, slopeE, slopeG, slopeR),
         "# relative step-to-step change of the total number: electrons rms %.2e (lag-1 autocorrelation %.2f), "
         "protons rms %.2e (%.2f)" % (dNe.std(), lag1(dNe), dNi.std(), lag1(dNi)),
         "# total change over the run: electrons %.3e, %s %.3e (relative)" % ((Ne[-1]-Ne[0])/Ne[0], args.ion_name, (Ni[-1]-Ni[0])/Ni[0]),
         "# share of the charge-noise power from the ions over the %d smallest k: %.3f" % (args.nk, pri.sum()/(pri.sum() + pre.sum())),
         "# correlation over k of log noise |rho|^2 with log |accumulated density change|^2: ions %.2f, electrons %.2f"
         % (logcorr(pr, li), logcorr(pr, le)),
         "# window %s, detrend %s; strongest |E_x|^2 below 0.2 w_pe over the band median, at the three smallest k: %s"
         % (args.window_shape, args.detrend, ", ".join("%.2e" % (0.5*(P0[j] + P0[-j])/pe[j-1]) for j in (1, 2, 3))),
         "# m, k*l_D, noise |E_x|^2, noise |rho/(eps0 K)|^2, ratio, ion noise share, |dn_i(T)|^2, |dn_e(T)|^2"]
for j in range(args.nk):
    lines.append("%3d %.5f %.4e %.4e %.3f %.3f %.3e %.3e" % (m[j], kk[j]*lD, pe[j], pg[j], pe[j]/pg[j],
                 pri[j]/(pri[j] + pre[j]), li[j], le[j]))
open(os.path.join(args.dirname, "lowk_noise.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:8]))
print("ratio E_x / Gauss over the first %d bins: median %.3f, range %.3f-%.3f" %
      (args.nk, np.median(pe/pg), (pe/pg).min(), (pe/pg).max()))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].loglog(kk*lD, pe, "k-", label=r"$|E_x|^2$")
ax[0].loglog(kk*lD, pg, "r--", label=r"$|\rho/(\varepsilon_0 K)|^2$")
ax[0].loglog(kk*lD, pe[0]*(kk/kk[0])**-2, ":", color="grey", label=r"$\propto k^{-2}$")
ax[0].set_xlabel(r"$k\lambda_D$"); ax[0].set_ylabel("median power in band"); ax[0].legend()
ax[0].set_title("noise %.1f-%.1f $\\omega_{pe}$" % tuple(args.band))
t = np.arange(1, nt)*dtout*wpe
ax[1].plot(t, np.cumsum(dNe), label="electrons"); ax[1].plot(t, np.cumsum(dNi), label="protons")
ax[1].set_xlabel(r"$t\,\omega_{pe}$"); ax[1].set_ylabel(r"$(N(t)-N(0))/N(0)$"); ax[1].legend()
ax[2].loglog(kk*lD, pri, "-", color="C1", label="ion charge noise")
ax[2].loglog(kk*lD, pre, "-", color="C0", label="electron charge noise")
if li.max() > 0:
    ax[2].loglog(kk*lD, li*pri.max()/li.max(), ":", color="C1", label=r"$|\Delta n_i(T)|^2$ (scaled)")
if le.max() > 0:
    ax[2].loglog(kk*lD, le*pre.max()/le.max(), ":", color="C0", label=r"$|\Delta n_e(T)|^2$ (scaled)")
ax[2].set_xlabel(r"$k\lambda_D$"); ax[2].set_ylabel("median power in band"); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(args.dirname, "lowk_noise.png"), dpi=130)
print("wrote lowk_noise.txt and lowk_noise.png")
