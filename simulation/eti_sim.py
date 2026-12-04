"""
ETI lock-in simulation for ear-EEG (sub-100 Hz probe).
Run:  python eti_sim.py      -> prints numbers + saves fig1..fig4 PNGs
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)
fs = 1000.0                      # sampling rate [Hz]

# ---------------- ETI model: Rs + (Rp || Cp) ----------------
Rs, Rp, Cp = 10e3, 500e3, 47e-9
def Z(f, Rs=Rs, Rp=Rp, Cp=Cp):
    w = 2*np.pi*np.asarray(f, float)
    return Rs + Rp/(1 + 1j*w*Rp*Cp)

# ---------------- signal generators ----------------
def eeg(N, rms=10e-6):
    """1/f^1.2 background + alpha bump, scaled to `rms` volts in 1-45 Hz."""
    f = np.fft.rfftfreq(N, 1/fs); f[0] = 1e-3
    amp = f**(-0.6) + 3.0*np.exp(-0.5*((f-10)/1.5)**2)
    amp[f < 0.5] = 0
    spec = amp*np.exp(1j*rng.uniform(0, 2*np.pi, f.size))
    x = np.fft.irfft(spec, N)
    band = np.fft.irfft(np.where((f >= 1) & (f <= 45), spec, 0), N)
    return x*rms/np.std(band)

def amp_noise(N, en=0.15e-6):
    """white amplifier + electrode thermal noise, density en [V/rtHz] (one-sided)"""
    return rng.normal(0, en*np.sqrt(fs/2), N)

def mains(N, t, a50=200e-6, a150=50e-6):
    return a50*np.cos(2*np.pi*50*t+1.0) + a150*np.cos(2*np.pi*150*t+0.3)

# ---------------- lock-in ----------------
def iq(x, t, f0):
    return x*np.cos(2*np.pi*f0*t), x*np.sin(2*np.pi*f0*t)

def boxcar_est(x, t, f0, T, I0):
    """single window (start of record) -> complex Z estimate"""
    n = int(round(T*fs))
    c, s = iq(x[:n], t[:n], f0)
    # x = A cos(wt+phi) -> <x cos> = A/2 cos(phi), <x sin> = -A/2 sin(phi)
    I, Q = c.mean(), s.mean()
    return (2*(I - 1j*Q))/I0        # complex Z = A e^{j phi}/I0

# ======================================================================
# EXP 1: Monte-Carlo error vs window T, compare with theory
# ======================================================================
I0, f0 = 1e-6, 30.0              # 30 Hz: T = k*0.1 s nulls 2*f0, 50 Hz mains+harmonics, 40 Hz ASSR
Zt = Z(f0)
A = I0*abs(Zt)
print(f"|Z({f0:.0f} Hz)| = {abs(Zt)/1e3:.1f} kOhm, angle = {np.degrees(np.angle(Zt)):.1f} deg, A = {A*1e3:.2f} mV")

Ts = np.array([0.1, 0.2, 0.5, 1.0, 2.0])
trials = 300
err_mc = []
for T in Ts:
    e = []
    for _ in range(trials):
        N = int(fs*(T+1)); t = np.arange(N)/fs
        x = (I0*Zt*np.exp(1j*2*np.pi*f0*t)).real + eeg(N) + amp_noise(N)
        e.append(boxcar_est(x, t, f0, T, I0)/Zt - 1)
    e = np.array(e)
    err_mc.append(np.std(e.real))      # relative |Z| error (real part of complex rel. error)
err_mc = np.array(err_mc)

# theory: local one-sided noise density at f0 (EEG + amp), measured from big synthetic record
big = eeg(int(fs*600)) + amp_noise(int(fs*600))
from scipy.signal import welch
ff, P = welch(big, fs, nperseg=4096)
en_f0 = np.sqrt(np.interp(f0, ff, P))      # V/rtHz (one-sided)
err_th = en_f0/(A*np.sqrt(Ts))
print(f"local noise density at f0: {en_f0*1e6:.3f} uV/rtHz")
for T, a, b in zip(Ts, err_mc, err_th):
    print(f"T={T:5.2f}s  MC rel.err={a:.2e}   theory e_n/(A*sqrt(T))={b:.2e}")

fig, ax = plt.subplots(figsize=(4.2, 3))
ax.loglog(Ts, err_mc, "o-", label="Monte-Carlo")
ax.loglog(Ts, err_th, "k--", label=r"$e_n/(A\sqrt{T})$")
ax.set_xlabel("integration time T [s]"); ax.set_ylabel(r"std of $|Z|$ relative error")
ax.grid(True, which="both", alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig("fig1_error_vs_T.png", dpi=200)

# ======================================================================
# EXP 2: SNR gain (bandwidth ratio) and mains leakage vs T (sinc nulls)
# ======================================================================
for B_in in (100.0,):
    for T in (0.1, 1.0):
        Bn = 1/(2*T)
        print(f"SNR gain vs {B_in:.0f} Hz band: T={T}s -> B_n={Bn} Hz -> G={B_in/(2*Bn):.0f} ({10*np.log10(B_in/(2*Bn)):.1f} dB)")

Tgrid = np.linspace(0.05, 1.2, 600)
leak_m, leak_i = [], []
for T in Tgrid:
    n = int(round(T*fs)); t = np.arange(n)/fs
    m = mains(n, t)
    c, s_ = iq(m, t, f0); z = 2*(c.mean() - 1j*s_.mean())/I0
    leak_m.append(abs(z)/abs(Zt))
    # image: pure tone only, error in |Z| from the 2*f0 term
    xt = (I0*Zt*np.exp(1j*2*np.pi*f0*t)).real
    c, s_ = iq(xt, t, f0); z = 2*(c.mean() - 1j*s_.mean())/I0
    leak_i.append(abs(abs(z)/abs(Zt) - 1))
leak_m = np.array(leak_m); leak_i = np.array(leak_i)
print(f"mains leakage: worst {leak_m.max():.2e}; at T=0.1 s {leak_m[np.argmin(abs(Tgrid-0.1))]:.2e}")
print(f"2f0 image leakage: worst over T grid {leak_i.max():.2e}; at T=0.1 s {leak_i[np.argmin(abs(Tgrid-0.1))]:.2e}; at T=0.0968*? (T=0.075): {leak_i[np.argmin(abs(Tgrid-0.075))]:.2e}")
fig, ax = plt.subplots(figsize=(4.4, 3))
ax.semilogy(Tgrid, leak_m+1e-12, label="50/150 Hz mains")
ax.semilogy(Tgrid, leak_i+1e-12, label=r"$2f_0$ mixing image")
ax.set_ylim(1e-9, 1e-1); ax.set_xlabel("integration time T [s]"); ax.set_ylabel(r"error / $|Z|$")
ax.legend(fontsize=7); ax.grid(True, which="both", alpha=.3)
fig.tight_layout(); fig.savefig("fig2_leak_vs_T.png", dpi=200)

# ======================================================================
# EXP 3: tracking an ETI step (motion): boxcar vs Kalman phasor tracker
# ======================================================================
Tsim = 12.0; N = int(fs*Tsim); t = np.arange(N)/fs
Rp_t = np.where(t < 6.0, 500e3, 150e3)            # electrode slips at t = 6 s
# smooth the step over 20 ms
k = np.ones(20)/20; Rp_t = np.convolve(np.pad(Rp_t, 20, mode='edge'), k, mode='same')[20:-20]
w0 = 2*np.pi*f0
Zt_t = Rs + Rp_t/(1 + 1j*w0*Rp_t*Cp)
phasor = Zt_t*I0
x = (phasor*np.exp(1j*w0*t)).real + eeg(N) + amp_noise(N) + mains(N, t)

def sliding_boxcar(x, T):
    n = int(round(T*fs))
    c = x*np.cos(w0*t); s = x*np.sin(w0*t)
    ker = np.ones(n)/n
    I = np.convolve(c, ker, mode="full")[:N]; Q = np.convolve(s, ker, mode="full")[:N]
    return 2*(I - 1j*Q)/I0

def kalman(x, q, r, nuis=(50.0, 150.0), qn=0.0, gate=None, qboost=1e3):
    """State: phasor (a,b) at f0 + nuisance phasors at mains harmonics (random walk).
       x_k = a cos + b sin + sum_n (a_n cos + b_n sin) + v."""
    fr = [f0] + list(nuis); m = 2*len(fr)
    s = np.zeros(m); Pm = np.eye(m)*(A**2)
    Qd = np.diag([q, q] + [qn]*(m-2))
    out = np.zeros(N, complex); hist = []
    for k_ in range(N):
        h = np.empty(m)
        for i, f in enumerate(fr):
            h[2*i] = np.cos(2*np.pi*f*t[k_]); h[2*i+1] = np.sin(2*np.pi*f*t[k_])
        Qk = Qd
        if gate is not None and len(hist) >= gate[0] and np.mean(hist[-gate[0]:]) > gate[1]*r:
            Qk = Qd.copy(); Qk[0, 0] *= qboost; Qk[1, 1] *= qboost
        Pp = Pm + Qk
        S = h @ Pp @ h + r
        Kg = Pp @ h / S
        inn = x[k_] - h @ s
        s = s + Kg*inn
        Pm = Pp - np.outer(Kg, h @ Pp)
        hist.append(inn**2)
        out[k_] = (s[0] - 1j*s[1])/I0
    return out

z_box_long  = sliding_boxcar(x, 1.0)
z_box_short = sliding_boxcar(x, 0.1)   # 3 cycles of 30 Hz -> nulls 2f0 & mains
r_meas = (en_f0**2)*fs/2   # white-equivalent per-sample variance
z_kal  = kalman(x, q=(A**2)*1e-11, r=r_meas, qn=(200e-6)**2*1e-9)
z_kal2 = kalman(x, q=(A**2)*1e-11, r=r_meas, qn=(200e-6)**2*1e-9, gate=(20, 4.0), qboost=1e5)

def rel(z): return np.abs(z)/np.abs(Zt_t) - 1
def settle(z, t_step=6.0, tol=0.02):
    e = np.abs(rel(z)); idx = np.where(t >= t_step)[0]
    bad = idx[e[idx] > tol]
    return (bad[-1]/fs - t_step) if bad.size else 0.0
def rms_static(z):
    m = (t > 3) & (t < 5.5); return np.std(rel(z)[m])
for name, z in [("boxcar 1.0 s", z_box_long), ("boxcar 0.1 s", z_box_short),
                ("Kalman+mains states", z_kal), ("Kalman+mains, gated", z_kal2)]:
    print(f"{name:26s} static rms err={rms_static(z):.2e}   2%-settling after step={settle(z)*1e3:7.0f} ms")

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(t, np.abs(Zt_t)/1e3, "k", lw=2, label="true")
ax.plot(t, np.abs(z_box_long)/1e3, label="boxcar 1 s")
ax.plot(t, np.abs(z_box_short)/1e3, label="boxcar 0.1 s", alpha=.7)
ax.plot(t, np.abs(z_kal2)/1e3, label="Kalman (gated)", color='C3')
ax.set_xlim(5.5, 8); ax.set_xlabel("t [s]"); ax.set_ylabel(r"$|Z(f_0)|$ [k$\Omega$]")
ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig("fig3_tracking.png", dpi=200)

# ======================================================================
# EXP 4: two-tone probe -> recover Rs, Rp, Cp (single tone cannot)
# ======================================================================
from scipy.optimize import least_squares
def fit(zmeas, freqs, p0=(5e3, 200e3, 20e-9)):
    def res(p):
        zm = Z(freqs, p[0]*1e0, p[1], p[2]*1e0)
        d = (zm - zmeas)/np.abs(zmeas)
        return np.r_[d.real, d.imag]
    sol = least_squares(res, p0, x_scale=[1e4, 1e5, 1e-8], bounds=([0, 1e3, 1e-10], [1e6, 1e8, 1e-5]))
    return sol.x

def run_fit(freqs, trials=200, T=1.0, I0=I0):
    out = []
    for _ in range(trials):
        N = int(fs*(T)); t = np.arange(N)/fs
        zm = []
        for f in freqs:
            x = sum((I0*Z(fx)*np.exp(1j*2*np.pi*fx*t)).real for fx in freqs) + eeg(N) + amp_noise(N) + mains(N, t)
            c, s = iq(x, t, f)
            zm.append(2*(c.mean() - 1j*s.mean())/I0)
        out.append(fit(np.array(zm), np.array(freqs)))
    out = np.array(out)
    return out

true = np.array([Rs, Rp, Cp])
emg = 5e-6   # EMG-burst-like white density [V/rtHz] for the stress case
def run_stress(freqs, I0s, extra, trials=60, T=1.0):
    out = []
    for _ in range(trials):
        N = int(fs*T); t = np.arange(N)/fs
        x = sum((I0s*Z(fx)*np.exp(1j*2*np.pi*fx*t)).real for fx in freqs) + eeg(N) + amp_noise(N) + mains(N, t)
        x = x + rng.normal(0, extra*np.sqrt(fs/2), N)
        zm = []
        for f in freqs:
            c, s_ = iq(x, t, f); zm.append(2*(c.mean() - 1j*s_.mean())/I0s)
        out.append(fit(np.array(zm), np.array(freqs)))
    return np.array(out)
print("stress: I0=50 nA, +5 uV/rtHz EMG, T=1 s")
for name, fr in [("10 & 80 Hz (IM-safe)", [10, 80]), ("30 & 90 Hz (IM-safe)", [30, 90]), ("30 & 60 Hz (IM-safe)", [30, 60]), ("10 & 70 Hz (IM hits 50)", [10, 70]), ("60 & 90 Hz (both on slope)", [60, 90])]:
    o = run_stress(fr, 50e-9, emg)
    sd = o.std(0)/true
    print(f"{name:22s} rel.std (Rs,Rp,Cp) = {sd[0]:.2e}, {sd[1]:.2e}, {sd[2]:.2e}")
# |Z| at an EEG frequency (10 Hz) predicted from single 31 Hz tone assuming WRONG Rp prior
print("true |Z(10Hz)| = %.1f kOhm" % (abs(Z(10))/1e3))
for Rp_true in (150e3, 500e3, 1.5e6):
    Zm = Z(30, Rp=Rp_true)
    # naive single-tone extrapolation: assume pure 1/f scaling of |Z|
    naive = abs(Zm)*30/10
    print(f"  Rp={Rp_true/1e3:6.0f}k : true |Z(10)|={abs(Z(10,Rp=Rp_true))/1e3:6.1f}k   naive 1/f extrapolation from 30 Hz={naive/1e3:6.1f}k")

# ======================================================================
# EXP 5: probe removal from the EEG path: notch vs coherent subtraction
#        (static ETI and ETI motion), and I0 sweep
# ======================================================================
from scipy.signal import iirnotch, filtfilt, welch
def box_c(x_, T):
    n = int(round(T*fs)); return np.convolve(x_, np.ones(n)/n, mode='same')
def est_centered(x_, tt, I0_, T=0.1):
    c = x_*np.cos(2*np.pi*f0*tt); s_ = x_*np.sin(2*np.pi*f0*tt)
    return 2*(box_c(c, T) - 1j*box_c(s_, T))/I0_
def make(depth, I0_, fm=0.7, Ts5=30.0):
    N = int(fs*Ts5); tt = np.arange(N)/fs
    Rp_m = Rp*(1 + depth*np.sin(2*np.pi*fm*tt)); Zm = Rs + Rp_m/(1 + 1j*2*np.pi*f0*Rp_m*Cp)
    e0 = eeg(N); n_ = amp_noise(N)
    return tt, e0, (I0_*Zm*np.exp(1j*2*np.pi*f0*tt)).real + e0 + n_
def leftover(sig, e0):
    sl = slice(3000, -3000)
    f_, P_ = welch((sig - e0)[sl], fs, nperseg=2048); m = (f_ >= 1) & (f_ <= 45)
    return np.sqrt(np.trapezoid(P_[m], f_[m]))
print("\nleftover (probe residue + notch damage) in 1-45 Hz, uV rms  [EEG itself = 10 uV]")
b, a = iirnotch(f0, Q=5, fs=fs)
for depth in (0.0, 0.05, 0.20):
    for I0_ in (1e-6, 1e-7):
        tt, e0, xx = make(depth, I0_)
        xn = filtfilt(b, a, xx)
        z = est_centered(xx, tt, I0_)
        xs = xx - (I0_*z*np.exp(1j*2*np.pi*f0*tt)).real
        print(f"ETI motion depth={depth:4.2f}, I0={I0_*1e9:5.0f} nA (A={I0_*abs(Zt)*1e3:6.1f} mV): notch {leftover(xn, e0)*1e6:7.2f} | coherent subtraction {leftover(xs, e0)*1e6:7.2f}")
# static suppression in dB for the headline numbers
tt, e0, xx = make(0.0, 1e-6)
xn = filtfilt(b, a, xx); z = est_centered(xx, tt, 1e-6); xs = xx - (1e-6*z*np.exp(1j*2*np.pi*f0*tt)).real
def tone_amp(sig):
    sl = slice(3000, -3000); c = sig[sl]*np.cos(2*np.pi*f0*tt[sl]); s_ = sig[sl]*np.sin(2*np.pi*f0*tt[sl]); return 2*np.hypot(c.mean(), s_.mean())
print(f"static: tone residue notch {tone_amp(xn)*1e6:.2f} uV ({20*np.log10(A/tone_amp(xn)):.0f} dB), coherent {tone_amp(xs)*1e6:.3f} uV ({20*np.log10(A/tone_amp(xs)):.0f} dB)")
f_, P_x = welch(xx[3000:-3000], fs, nperseg=4096); _, P_n = welch(xn[3000:-3000], fs, nperseg=4096)
_, P_s = welch(xs[3000:-3000], fs, nperseg=4096); _, P_e = welch(e0[3000:-3000], fs, nperseg=4096)
tt2, e02, xx2 = make(0.2, 1e-7); xs2 = xx2 - (1e-7*est_centered(xx2, tt2, 1e-7)*np.exp(1j*2*np.pi*f0*tt2)).real; xn2 = filtfilt(b, a, xx2)
_, P_s2 = welch(xs2[3000:-3000], fs, nperseg=4096); _, P_n2 = welch(xn2[3000:-3000], fs, nperseg=4096)
fig, ax = plt.subplots(figsize=(5, 3.1))
ax.semilogy(f_, np.sqrt(P_e)*1e6, "k:", label="EEG only")
ax.semilogy(f_, np.sqrt(P_n2)*1e6, label="notch (20% ETI motion)", alpha=.8)
ax.semilogy(f_, np.sqrt(P_s2)*1e6, label="coherent subtr. (20% motion)", alpha=.8)
ax.semilogy(f_, np.sqrt(P_s)*1e6, label="coherent subtr. (static)", alpha=.6)
ax.set_xlim(0, 100); ax.set_ylim(1e-3, 1e2); ax.set_xlabel("f [Hz]"); ax.set_ylabel(r"ASD [$\mu$V/$\sqrt{Hz}$]")
ax.legend(fontsize=6); ax.grid(alpha=.3, which="both"); fig.tight_layout(); fig.savefig("fig4_probe_removal.png", dpi=200)

print("\nI0 sweep (f0=30 Hz, T=0.1 s):  A, dynamic range vs 10 uV EEG, ADC bits (1 uV LSB, +-1.5A), rel.|Z| err from EEG+amp (0.27 uV/rtHz) and EMG-burst (5 uV/rtHz), mains-leak if T not null (200 uV mains)")
for I0_ in (10e-9, 50e-9, 100e-9, 1e-6, 10e-6):
    Aa = I0_*abs(Zt)
    print(f"I0={I0_*1e9:7.0f} nA  A={Aa*1e3:8.2f} mV  DR={20*np.log10(Aa/10e-6):5.1f} dB  bits={np.log2(3*Aa/1e-6):5.1f}  err_EEG={en_f0/(Aa*np.sqrt(0.1)):.1e}  err_EMG={5e-6/(Aa*np.sqrt(0.1)):.1e}  mains-leak-worst={200e-6/Aa*0.0219:.1e}")

# ======================================================================
# Worked numbers for the report (analytic)
# ======================================================================
print("\n--- analytic worked numbers ---")
for f in (10, 30, 70):
    z = Z(f); print(f"|Z({f} Hz)| = {abs(z)/1e3:6.1f} kOhm, phase {np.degrees(np.angle(z)):6.1f} deg")
print(f"corner fc = 1/(2 pi Rp Cp) = {1/(2*np.pi*Rp*Cp):.2f} Hz")
Vprobe = I0*abs(Zt); print(f"probe voltage {Vprobe*1e3:.1f} mV vs EEG 10 uV -> {20*np.log10(Vprobe/10e-6):.1f} dB")
print("bits for 1 uV LSB over +-1.5*A: %.1f" % np.log2(2*1.5*Vprobe/1e-6))
print("shunt error |Z|/R_shunt for 10 Mohm: %.1f %%" % (100*abs(Zt)/10e6))
print("current-source Rout needed for 0.1%% error: %.0f Mohm" % (abs(Zt)/1e-3/1e6))
