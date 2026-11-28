from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from .features import LINEALES, LINEALES_POR, VARIABLES
SIGNO = dict(Axb=-1, BWI=+1, F80=+1, g_fino=-1, g_grueso=+1, nfeed=-1, sec=-1)
def ancla(resid: pd.Series, ventana_h: int, rezago_h: int, min_horas: int = 6) -> pd.Series:
    s = resid.dropna()
    if s.empty:
        return pd.Series(0.0, index=resid.index)
    a = (s.resample("1h").median()
          .rolling(ventana_h, min_periods=min_horas).median()
          .shift(rezago_h))
    return a.reindex(resid.index, method="ffill").fillna(0.0)
@dataclass
class ModeloCE:
    linea: int
    variante: str = "monitoreo"
    coef: pd.Series | None = None
    banda: tuple = (-0.11, 0.15)
    banda_ml: tuple | None = None
    ventana_h: int = 24
    rezago_h: int = 1
    min_horas: int = 6
    estabilidad: dict = field(default_factory=dict)
    rango: dict = field(default_factory=dict)
    metricas: dict = field(default_factory=dict)
    version: str = ""
    ml: object = None
    ml_vars: list = field(default_factory=list)
    @property
    def vlog(self) -> list[str]:
        return VARIABLES[self.variante]
    def _X(self, d: pd.DataFrame, camps=None) -> pd.DataFrame:
        c = {f"ln_{v}": np.log(np.clip(d[v].to_numpy(float), 1e-6, None)) for v in self.vlog}
        for v in LINEALES_POR.get(self.variante, LINEALES):
            if v in d:
                c[v] = d[v].to_numpy(float)
        if camps is not None:
            for k in camps[1:]:
                c[f"FE_{k}"] = (d["camp"].to_numpy() == k).astype(float)
        c["const"] = np.ones(len(d))
        return pd.DataFrame(c, index=d.index)
    def _lin(self, d: pd.DataFrame) -> np.ndarray:
        return self._X(d)[self.coef.index].to_numpy() @ self.coef.to_numpy()
    def ajustar(self, d: pd.DataFrame) -> "ModeloCE":
        camps = sorted(d["camp"].dropna().unique())
        X = self._X(d, camps)
        lo, hi = [], []
        for col in X.columns:
            s = SIGNO.get(col.replace("ln_", ""))
            if col == "breakin":
                lo.append(0.0); hi.append(np.inf)
            elif s is None:
                lo.append(-np.inf); hi.append(np.inf)
            else:
                lo.append(0.0 if s > 0 else -np.inf)
                hi.append(0.0 if s < 0 else np.inf)
        sol = lsq_linear(X.to_numpy(), np.log(d.CE.to_numpy()), bounds=(np.array(lo), np.array(hi)))
        b = pd.Series(sol.x, index=X.columns)
        fe = [c for c in b.index if c.startswith("FE_")]
        b["const"] = b["const"] + float(np.mean([0.0] + [b[c] for c in fe]))
        self.coef = b.drop(fe)
        r = self.residuo_final(d, con_ml=False)
        self.banda = tuple(float(x) for x in np.nanpercentile(r, [5, 95]))
        self.rango = {v: [float(d[v].quantile(.01)), float(d[v].quantile(.99))]
                      for v in self.vlog + ["Mt", "CE"]}
        return self
    def residuo_fisico(self, d: pd.DataFrame) -> pd.Series:
        return pd.Series(np.log(d.CE.to_numpy()) - self._lin(d), index=d.index)
    def ancla_de(self, d: pd.DataFrame) -> pd.Series:
        return ancla(self.residuo_fisico(d), self.ventana_h, self.rezago_h, self.min_horas)
    def ajustar_ml(self, d: pd.DataFrame, variables: list[str], hiper: dict) -> "ModeloCE":
        from sklearn.ensemble import HistGradientBoostingRegressor
        dm = d.dropna(subset=variables)
        r = (self.residuo_fisico(dm) - self.ancla_de(d).reindex(dm.index)).to_numpy()
        self.ml = HistGradientBoostingRegressor(**hiper).fit(dm[variables].to_numpy(), r)
        self.ml_vars = list(variables)
        rr = r - self.ml.predict(dm[variables].to_numpy())
        self.banda_ml = tuple(float(x) for x in np.percentile(rr, [5, 95]))
        return self
    def predecir(self, d: pd.DataFrame, anc: pd.Series | None = None,
                 con_ml: bool = True) -> pd.DataFrame:
        ln = self._lin(d)
        a = (anc if anc is not None else self.ancla_de(d)).reindex(d.index).fillna(0.0)
        ln = ln + a.to_numpy()
        usa_ml = con_ml and self.ml is not None
        banda = self.banda
        if usa_ml:
            z = d[self.ml_vars]
            okz = z.notna().all(axis=1).to_numpy()
            aj = np.zeros(len(d))
            if okz.any():
                aj[okz] = self.ml.predict(z.to_numpy()[okz])
            ln = ln + aj
            banda = self.banda_ml or self.banda
        ce = np.exp(ln)
        out = pd.DataFrame({"CE_obs": d.CE, "CE_esperado": ce,
                            "p5": ce * np.exp(banda[0]), "p95": ce * np.exp(banda[1]),
                            "ancla": a.to_numpy()}, index=d.index)
        out["desviacion_pct"] = (out.CE_obs / out.CE_esperado - 1) * 100
        out["fuera_banda"] = ((out.CE_obs > out.p95) | (out.CE_obs < out.p5)).astype(int)
        out["usa_ml"] = int(usa_ml)
        return out
    def residuo_final(self, d: pd.DataFrame, con_ml: bool = True) -> np.ndarray:
        p = self.predecir(d, con_ml=con_ml)
        return np.log(p.CE_obs / p.CE_esperado).to_numpy()
    def excursiones(self, d: pd.DataFrame, minimo_min: int = 15) -> pd.DataFrame:
        p = self.predecir(d)
        fuera = p.fuera_banda.astype(bool)
        g = (fuera != fuera.shift()).cumsum()
        filas = []
        for _, x in p[fuera].groupby(g[fuera]):
            if len(x) < minimo_min:
                continue
            dd = d.loc[x.index]
            filas.append({"inicio": x.index[0], "fin": x.index[-1], "minutos": len(x),
                          "desv_pct": round(float(x.desviacion_pct.mean()), 1),
                          "CE_obs": round(float(x.CE_obs.mean()), 2),
                          "CE_esp": round(float(x.CE_esperado.mean()), 2),
                          "TPH": round(float(dd.TPH.mean())),
                          **{v: round(float(dd[v].mean()), 3) for v in self.vlog}})
        return pd.DataFrame(filas)
    def whatif(self, d: pd.DataFrame, cambios: dict, estricto: bool = True,
               estab_max: float = 50, fuera_max: float = 10) -> dict:
        avisos, aplicados = [], []
        e = d.copy()
        for k, v in cambios.items():
            est = self.estabilidad.get(f"ln_{k}", self.estabilidad.get(k))
            if est is None or isinstance(est, str):
                avisos.append(f"{k}: coeficiente nulo o sin medida de estabilidad — rechazado")
                if estricto:
                    continue
            elif est > estab_max:
                avisos.append(f"{k}: coeficiente varía ±{est:.0f} % entre campañas — rechazado")
                if estricto:
                    continue
            if k == "Mt":
                e["Mt"] = v; e["reloj"] = v / 10.0; e["breakin"] = np.exp(-v / 0.6)
            else:
                e[k] = d[k] * (1 + v / 100)
                lo, hi = self.rango.get(k, (-np.inf, np.inf))
                pct = float(((e[k] < lo) | (e[k] > hi)).mean() * 100)
                if pct > fuera_max:
                    avisos.append(f"{k}: {pct:.0f} % del escenario fuera del rango entrenado "
                                  f"[{lo:.3g}, {hi:.3g}] — extrapolación")
            aplicados.append(k)
        dce = float(np.mean(np.exp(self._lin(e) - self._lin(d))) - 1) * 100
        return {"cambios_aplicados": aplicados,
                "delta_CE_pct": round(dce, 2),
                "delta_TPH_pct": round((1 / (1 + dce / 100) - 1) * 100, 2),
                "avisos": avisos}
    def diagnostico(self, d: pd.DataFrame, t0, t1) -> pd.DataFrame:
        a, b = d.loc[t0], d.loc[t1]
        X = self._X(d)[self.coef.index]
        an = self.ancla_de(d)
        contrib = ((X.loc[b.index].mean() - X.loc[a.index].mean()) * self.coef).drop("const") * 100
        contrib["ancla (estado del molino)"] = (an.loc[b.index].mean() - an.loc[a.index].mean()) * 100
        tot = float(contrib.sum())
        obs = float((np.log(b.CE.mean()) - np.log(a.CE.mean())) * 100)
        out = contrib.sort_values(key=abs, ascending=False).round(2).to_frame("aporte_pct")
        out.loc["TOTAL modelado"] = round(tot, 2)
        out.loc["observado"] = round(obs, 2)
        out.loc["sin explicar"] = round(obs - tot, 2)
        return out
    def guardar(self, carpeta: str | Path) -> None:
        carpeta = Path(carpeta); carpeta.mkdir(parents=True, exist_ok=True)
        nombre = f"sag{self.linea}_{self.variante}"
        json.dump({"linea": self.linea, "variante": self.variante, "version": self.version,
                   "coef": {k: float(v) for k, v in self.coef.items()},
                   "banda": list(self.banda), "banda_ml": list(self.banda_ml) if self.banda_ml else None,
                   "ventana_h": self.ventana_h, "rezago_h": self.rezago_h, "min_horas": self.min_horas,
                   "estabilidad_LOCO_pct": self.estabilidad, "rango_entrenado": self.rango,
                   "metricas": self.metricas, "ml_vars": self.ml_vars},
                  open(carpeta / f"{nombre}.json", "w"), ensure_ascii=False, indent=1, default=str)
        if self.ml is not None:
            joblib.dump(self.ml, carpeta / f"{nombre}_ml.joblib")
    @classmethod
    def cargar(cls, carpeta: str | Path, linea: int, variante: str = "monitoreo",
               con_ml: bool = True) -> "ModeloCE":
        carpeta = Path(carpeta)
        nombre = f"sag{linea}_{variante}"
        j = json.load(open(carpeta / f"{nombre}.json"))
        m = cls(linea=j["linea"], variante=j["variante"], coef=pd.Series(j["coef"]),
                banda=tuple(j["banda"]), banda_ml=tuple(j["banda_ml"]) if j.get("banda_ml") else None,
                ventana_h=j["ventana_h"], rezago_h=j["rezago_h"], min_horas=j.get("min_horas", 6),
                estabilidad=j.get("estabilidad_LOCO_pct", {}), rango=j.get("rango_entrenado", {}),
                metricas=j.get("metricas", {}), version=j.get("version", ""),
                ml_vars=j.get("ml_vars", []))
        f = carpeta / f"{nombre}_ml.joblib"
        if con_ml and f.exists():
            m.ml = joblib.load(f)
        return m