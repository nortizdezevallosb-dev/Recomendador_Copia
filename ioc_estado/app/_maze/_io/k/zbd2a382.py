from __future__ import annotations
__file__ = r'/home/datalab/.ioc_estado/app/morrell_c.py'
import numpy as np
from scipy.optimize import brentq
G = 9.81
GEO = {"SAG1": dict(D=11.8, L=6.55, Dt=2.95, cono=15.0), "SAG2": dict(D=11.8, L=6.55, Dt=2.95, cono=15.0)}
DENS = dict(E=0.40, U=1.0, ro=2.75, rb=7.8, rp=1.90)
K_IND = 1.26
def _S(d=DENS):
    return (d["rp"] - 1) / (d["ro"] - 1)
def volumen(D, L, Dt, cono):
    rm, rt = D / 2, Dt / 2
    Ld = (rm - rt) * np.tan(np.radians(cono))
    vc = np.pi * Ld / 3 * (rm ** 2 + rm * rt + rt ** 2)
    return np.pi * rm ** 2 * L + 2 * vc, Ld
def forma(Jt, phi, rm, Nm):
    lim = 0.35 * (3.364 - Jt)
    phic = phi if phi > lim else lim
    thT = 2.5307 * (1.2796 - Jt) * (1 - np.exp(-19.42 * (phic - phi))) + np.pi / 2
    thS = np.pi / 2 - (thT - np.pi / 2) * ((0.3386 + 0.1041 * phi) + (1.54 - 2.5673 * phi) * Jt)
    a = 2 * np.pi + thS - thT
    rbar = rm / 2 * (1 + np.sqrt(max(1 - 2 * np.pi * Jt / a, 0)))
    tc = (2 * np.pi - thT + thS) / (2 * np.pi * Nm)
    tf = np.sqrt(max(2 * rbar * (np.sin(thS) - np.sin(thT)) / G, 0))
    beta = tc / (tc + tf)
    ri = rm * np.sqrt(max(1 - 2 * np.pi * beta * Jt / a, 0))
    return thT, thS, ri
def potencia(Jt, Jb, rpm, D=11.8, L=6.55, Dt=2.95, cono=15.0, k=K_IND, d=DENS):
    rm, rt = D / 2, Dt / 2
    _, Ld = volumen(D, L, Dt, cono)
    Nm = rpm / 60.0
    phi = rpm / (42.3 / np.sqrt(D))
    thT, thS, ri = forma(Jt, phi, rm, Nm)
    S, E, U = _S(d), d["E"], d["U"]
    rc = (Jt * d["ro"] * (1 - E + E * U * S) + Jb * (d["rb"] - d["ro"]) * (1 - E) + Jt * E * U * (1 - S)) / Jt
    z = (1 - Jt) ** 0.4532
    ds = np.sin(thS) - np.sin(thT)
    pt = (np.pi * G * L * Nm * rm / (3 * (rm - z * ri)) * (2 * rm ** 3 - 3 * z * rm ** 2 * ri + ri ** 3 * (3 * z - 2)) * rc * ds
          + L * rc * (Nm * rm * np.pi / (rm - z * ri)) ** 3 * ((rm - z * ri) ** 4 - ri ** 4 * (z - 1) ** 4))
    pc1 = (np.pi * G * Ld * Nm / (3 * (rm - rt)) * (rm ** 4 - 4 * rm * ri ** 3 + 3 * ri ** 4) * rc * ds
           + 2 * np.pi ** 3 * Nm ** 3 * Ld * rc / (5 * (rm - rt)) * (rm ** 5 - 5 * rm * ri ** 4 + 4 * ri ** 5))
    neta = pt + 2 * pc1
    vacio = 1.68 * D ** 2.05 * (phi * (0.667 * Ld + L)) ** 0.82
    return dict(bruta=vacio + k * neta, neta=neta, vacio=vacio, phi=phi, thT=thT, thS=thS, ri=ri, rc=rc)
def masa(Jt, Jb, V, d=DENS):
    E = d["E"]
    return V * (Jb * (1 - E) * d["rb"] + (Jt - Jb) * (1 - E) * d["ro"] + Jt * E * d["rp"])
def jt_de_masa(W, Jb, V, d=DENS):
    E = d["E"]
    return (W / V - Jb * (1 - E) * (d["rb"] - d["ro"])) / ((1 - E) * d["ro"] + E * d["rp"])
def invertir_jb(W, P, rpm, V, D=11.8, L=6.55, Dt=2.95, cono=15.0, k=K_IND, d=DENS, lo=0.06, hi=0.26):
    f = lambda jb: potencia(jt_de_masa(W, jb, V, d), jb, rpm, D, L, Dt, cono, k, d)["bruta"] - P
    a, b = f(lo), f(hi)
    if np.sign(a) == np.sign(b):
        return np.nan, np.nan
    jb = brentq(f, lo, hi, xtol=1e-4)
    return jb, jt_de_masa(W, jb, V, d)