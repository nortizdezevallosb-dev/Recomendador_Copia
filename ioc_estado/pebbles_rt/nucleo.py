from __future__ import annotations
import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
RAIZ_MODELOS = Path(__file__).resolve().parent / "modelos"
sys.path.insert(0, str(Path(__file__).resolve().parent / "_modelo"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import alimentacion as al
MINS = ["Cu", "CuS", "CuCN", "Cpy", "Cc", "Cao", "Mont", "Py"]
LAGS = [1, 2, 3, 5, 8, 12, 20, 30]
DIN = ["lRPM", "Peso", "lPot", "lAgua", "lTPH", "lImp"]
VENTANA_MIN = 300
CALENTAMIENTO_MIN = 120
SENALES = [
    "TPH", "RPM", "Peso", "Potencia", "Agua", "Impactos", "Presion_A", "P80", "Finos", "Torque",
    "ZV", "Retorno", "ZV_Agua", "Trommel_Agua", "recarga_kg", "kg_ult_24h", "min_desde_recarga",
    "bomba1", "bomba2", "bomba3", "bomba4", "otra_RPM",
    "Axb_al", "BWI_al", "publicable", "edad_pila", "nivel_pila", "deficit",
] + [f"{x}_al" for x in MINS] + [f"feeder{i}" for i in (1, 2, 3, 4)] + [f"runstop{i}" for i in (1, 2, 3, 4)]
@dataclass
class Estado:
    linea: str
    M: float = 100.0
    kalman_b: float = 0.0
    kalman_P: float = 1.0
    kalman_hora: str | None = None
    b_hist: dict = field(default_factory=dict)
    ultimo_minuto: str | None = None
    campana: str | None = None
    bolas_kg_acum: float = 0.0
    t_acum: float = 0.0
    calentado: bool = False
    min_desde_arranque: float = 0.0
    def guardar(self, ruta: Path):
        ruta.write_text(json.dumps(asdict(self), indent=2))
    @staticmethod
    def cargar(ruta: Path, linea: str) -> "Estado":
        if ruta.exists():
            return Estado(**json.loads(ruta.read_text()))
        return Estado(linea=linea)
def variables(crudo: pd.DataFrame, pila: bool, est: Estado, crudo7: pd.DataFrame | None = None) -> pd.DataFrame:
    import modelo_pebbles_1min as mp
    d = pd.DataFrame(index=crudo.index)
    d["TPH"], d["RPM"], d["Peso"] = crudo.TPH, crudo.RPM, crudo.Peso
    d["Agua"], d["Intensidad_Impactos"] = crudo.Agua, crudo.Impactos
    d["Presion_A"], d["P80"], d["Finos"] = crudo.Presion_A, crudo.P80, crudo.Finos
    d["Axb_al"], d["BWI_al"] = crudo.Axb_al, crudo.BWI_al
    d["Retorno"] = crudo.Retorno.clip(lower=0)
    d["Gen"] = crudo.ZV
    for x in MINS:
        d[f"{x}_al"] = crudo[f"{x}_al"]
    d["edad salida p50 (min)"] = crudo.edad_pila
    d["Nivel Stock Pile"] = crudo.nivel_pila
    d["w_giro"] = giro(crudo)
    X = mp.features(d, pila, retorno=False)
    B = pd.DataFrame(index=crudo.index)
    B["lRPM"] = np.log(crudo.RPM.clip(lower=0.1))
    B["Peso"] = crudo.Peso
    B["lPot"] = np.log(crudo.Potencia.clip(lower=1))
    B["lAgua"] = np.log(crudo.Agua.clip(lower=1))
    B["lTPH"] = np.log(crudo.TPH.clip(lower=1))
    B["lImp"] = np.log(crudo.Impactos.clip(lower=0.1))
    cols = {}
    for c in DIN:
        s = B[c]
        cols[f"{c}_0"] = s
        for L in LAGS:
            cols[f"{c}_l{L}"] = s.shift(L)
        for w in [1, 3, 5, 10]:
            cols[f"{c}_d{w}"] = s - s.shift(w)
        cols[f"{c}_dev30"] = s - s.rolling(30, min_periods=10).mean()
    cols["ZV_Agua"], cols["Trommel_Agua"] = crudo.ZV_Agua, crudo.Trommel_Agua
    marcha = crudo.RPM > 6
    mda = minutos_desde(marcha)
    if bool(marcha.iloc[0]) and not (~marcha).any():
        mda = mda + max(est.min_desde_arranque - 1, 0)
    cols["min_desde_arranque"] = mda.clip(upper=720)
    rpm_cambio = crudo.RPM.diff().abs() > 0.05
    cols["min_desde_cambio_rpm"] = (~rpm_cambio).groupby(rpm_cambio.cumsum()).cumsum().clip(upper=240).astype(float)
    X = pd.concat([X, pd.DataFrame(cols, index=crudo.index)], axis=1)
    bombas = crudo[["bomba1", "bomba2", "bomba3", "bomba4"]]
    X["bombas_min"] = bombas.min(axis=1)
    X["bombas_min_m15"] = X.bombas_min.rolling(15, min_periods=5).mean()
    X["bombas_sum"] = bombas.sum(axis=1)
    nfe = sum(((crudo[f"runstop{i}"] == 1) & (crudo[f"feeder{i}"] > 5)).astype(float) for i in (1, 2, 3, 4))
    X["n_feeders_linea"] = nfe
    X["n_feeders_linea_m15"] = nfe.rolling(15, min_periods=5).mean()
    X["otra_linea_parada"] = (crudo.otra_RPM <= 6).astype(float)
    X = X.join(bolas(crudo, est, crudo7))
    X = X.join(al.variables(crudo))
    return X.astype("float32")
def giro(crudo: pd.DataFrame) -> pd.Series:
    return np.sign(crudo.Torque).where(crudo.RPM > 6).ffill().bfill()
def minutos_desde(flag: pd.Series) -> pd.Series:
    f = flag.fillna(False).astype(bool)
    g = (f & ~f.shift(1, fill_value=False)).cumsum()
    return f.groupby(g).cumsum().astype(float).where(f)
def bolas(crudo: pd.DataFrame, est: Estado, crudo7: pd.DataFrame | None = None) -> pd.DataFrame:
    larga = crudo7 if crudo7 is not None else crudo
    kgL = larga.recarga_kg.clip(lower=0).fillna(0)
    tL = larga.TPH.clip(lower=0).fillna(0) / 60
    kg7 = kgL.rolling("7D").sum().reindex(crudo.index)
    t7 = tL.rolling("7D").sum().reindex(crudo.index)
    kg = crudo.recarga_kg.clip(lower=0).fillna(0)
    t = crudo.TPH.clip(lower=0).fillna(0) / 60
    gpt7 = (kg7 * 1000 / t7.where(t7 > 1e4)).clip(upper=2000)
    solape = crudo.loc[:pd.Timestamp(est.ultimo_minuto)] if est.ultimo_minuto else crudo.iloc[:0]
    kg0 = est.bolas_kg_acum - float(solape.recarga_kg.clip(lower=0).fillna(0).sum())
    t0 = est.t_acum - float((solape.TPH.clip(lower=0).fillna(0) / 60).sum())
    kg_ac = kg0 + kg.cumsum()
    t_ac = t0 + t.cumsum()
    gpt_camp = (kg_ac * 1000 / t_ac.where(t_ac > 1e5))
    return pd.DataFrame({"bolas_kg_24h": crudo.kg_ult_24h, "bolas_kg_7d": kg7, "bolas_gpt_7d": gpt7,
                         "bolas_exceso_gpt": gpt7 - gpt_camp,
                         "bolas_min_desde_recarga": crudo.min_desde_recarga.clip(upper=2880)}, index=crudo.index)
class Fisica:
    def __init__(self, params: dict, ref: dict, rc: float):
        self.p = dict(zip(params["names"], params["trainval"]))
        self.ref = ref
        self.rc = rc
    def tasas(self, crudo: pd.DataFrame, X: pd.DataFrame, campana: str):
        p, r = self.p, self.ref
        z = lambda s, k: (s - r[k][0]) / r[k][1]
        rpm = np.where(crudo.RPM > 1, crudo.RPM / 9.0, 0.0)
        phi = p.get(f"ln_phi_{campana}", 0.0)
        kd = np.exp(p["ln_kd0"] + p["a_P"] * z(crudo.Peso, "peso") + phi) * rpm ** p["a_R"]
        kb = np.exp(p["ln_kb0"] + p["b_A"] * z(crudo.Axb_al, "axb")
                    + (p.get("b_B", 0.0) * z(X.bolas_gpt_7d, "bolas") if "b_B" in p else 0.0)) * rpm ** p["b_R"]
        fc = 1 / (1 + np.exp(-(p["logit_fc0"] - p["c_F"] * z(crudo.Finos, "finos"))))
        return np.asarray(kd), np.asarray(kb), np.asarray(fc)
    def simular(self, crudo, X, campana, M0):
        kd, kb, fc = self.tasas(crudo, X, campana)
        F = crudo.TPH.clip(lower=0).fillna(0).values
        R = crudo.Retorno.clip(lower=0).fillna(0).values
        n = len(crudo); M = np.empty(n); m = float(M0)
        for t in range(n):
            M[t] = m
            entra = (F[t] * fc[t] + R[t] * self.rc) / 60
            sale = min(kd[t] + kb[t], 0.95) * m
            if not (np.isfinite(entra) and np.isfinite(sale)):
                continue
            m = max(0.0, m + entra - sale)
        zv = np.r_[np.nan, 60 * kd[:-1] * M[:-1]]
        est = pd.DataFrame({"fen_log": np.log(np.clip(zv, 1, None)), "M_log": np.log(np.clip(M, 1e-3, None)),
                            "kd": kd, "kb": kb, "clasif": kd / (kd + kb), "fc": fc}, index=crudo.index)
        return est, m
class Ancla:
    def __init__(self, q: float, r: float, rezago_h: int = 1):
        self.q, self.r, self.rezago = q, r, rezago_h
    def actualizar(self, est: Estado, res_min: pd.Series, hasta: pd.Timestamp):
        g = res_min.resample("1h")
        rh = g.mean().where(g.count() >= 20)
        rh = rh[rh.index + pd.Timedelta(hours=1) <= hasta]
        ult = pd.Timestamp(est.kalman_hora) if est.kalman_hora else None
        b, P = est.kalman_b, est.kalman_P
        for h, zv in rh.items():
            if ult is not None and h <= ult:
                continue
            P += self.q
            if not np.isnan(zv):
                K = P / (P + self.r); b += K * (zv - b); P *= (1 - K)
            est.b_hist[h.isoformat()] = b
            ult = h
        est.kalman_b, est.kalman_P = b, P
        est.kalman_hora = ult.isoformat() if ult is not None else None
        est.b_hist = {k: v for k, v in sorted(est.b_hist.items())[-240:]}
    def aplicar(self, est: Estado, idx: pd.DatetimeIndex) -> pd.Series:
        s = pd.Series({pd.Timestamp(k): v for k, v in est.b_hist.items()}).sort_index()
        if s.empty:
            return pd.Series(0.0, index=idx)
        s = s.shift(self.rezago + 1)
        return s.reindex(idx.floor("h"), method="ffill").fillna(0.0).set_axis(idx)
class Motor:
    def __init__(self, linea: str, cfg: dict, dir_estado: Path):
        self.L = linea
        self.cfg = cfg
        m = cfg["modelos"][linea]
        paq = joblib.load(RAIZ_MODELOS / m["gb"])
        self.gb = paq["model"] if isinstance(paq, dict) else paq
        self.cols_modelo = paq.get("features") if isinstance(paq, dict) else None
        self.fisica = Fisica(json.loads((RAIZ_MODELOS / m["fisico"]).read_text()), m["z_ref"], cfg["r_c_por_linea"][linea])
        a = json.loads((RAIZ_MODELOS / cfg["ancla"]).read_text())[linea]
        self.ancla = Ancla(a["q"], a["r"], cfg.get("rezago_ancla_h", 1))
        self.banda = a["banda"]
        self.pila = m.get("pila", False)
        self.filtrar_tph = m.get("filtrar_picos_tph", False)
        self.campana = m["campana"]
        self.ruta_estado = dir_estado / f"estado_{linea}.json"
        self.estado = Estado.cargar(self.ruta_estado, linea)
    def puntuar(self, crudo: pd.DataFrame, publicar_desde: pd.Timestamp | None = None,
                crudo7: pd.DataFrame | None = None) -> pd.DataFrame:
        crudo = self._preparar(crudo.sort_index())
        ult_previo = self.estado.ultimo_minuto
        X = variables(crudo, self.pila, self.estado, crudo7)
        M0 = self.estado.M if self.estado.calentado else self._M_inicial(crudo, X)
        estados, M_fin = self.fisica.simular(crudo, X, self.campana, M0)
        Z = X.assign(**{c: estados[c] for c in estados.columns})
        cols = self.cols_modelo or self.cfg["modelos"][self.L]["features"]
        valido = X[["lTPH", "lRPM", "lAxb"]].notna().all(axis=1) & (crudo.TPH > 1500) & (crudo.RPM > 6)
        p = pd.Series(np.nan, index=crudo.index)
        if valido.any():
            p[valido] = self.gb.predict(Z.loc[valido, cols]) + estados.fen_log[valido]
        y = np.log(crudo.ZV.where(self._op(crudo)))
        self.ancla.actualizar(self.estado, (y - p), crudo.index[-1])
        b = self.ancla.aplicar(self.estado, crudo.index)
        pk = p + b
        out = pd.DataFrame({
            "REAL_TH": crudo.ZV.where(self._op(crudo)),
            "ESPERADO_TH": np.exp(pk),
            "BANDA_INF_TH": np.exp(pk + self.banda[0]),
            "BANDA_SUP_TH": np.exp(pk + self.banda[1]),
            "MASA_RANGO_PEBBLE_T": np.exp(estados.M_log),
            "DERIVA_ANCLA_PCT": (np.exp(b) - 1) * 100,
            "EXCLUIR": (~self._op(crudo)).astype(int),
        }, index=crudo.index)
        out["RESIDUO_TH"] = out.REAL_TH - out.ESPERADO_TH
        out["DESVIACION_PCT"] = (out.REAL_TH / out.ESPERADO_TH - 1) * 100
        self.estado.min_desde_arranque = float(np.nan_to_num(X['min_desde_arranque'].iloc[-1]))
        self.estado.M = float(M_fin) if np.isfinite(M_fin) and M_fin > 0 else self.estado.M
        self.estado.ultimo_minuto = crudo.index[-1].isoformat()
        self.estado.calentado = True
        nuevos = crudo.loc[crudo.index > pd.Timestamp(ult_previo)] if ult_previo else crudo
        self.estado.bolas_kg_acum += float(nuevos.recarga_kg.clip(lower=0).fillna(0).sum())
        self.estado.t_acum += float((nuevos.TPH.clip(lower=0).fillna(0) / 60).sum())
        if publicar_desde is not None:
            out = out.loc[out.index >= publicar_desde]
        return out
    def inicializar_acumulados(self, fuente, hasta: pd.Timestamp):
        ini = pd.Timestamp(self.cfg["modelos"][self.L]["inicio_campana"])
        d = fuente.leer(self.L, ini, hasta)[["recarga_kg", "TPH"]]
        self.estado.bolas_kg_acum = float(d.recarga_kg.clip(lower=0).fillna(0).sum())
        self.estado.t_acum = float((d.TPH.clip(lower=0).fillna(0) / 60).sum())
        self.estado.ultimo_minuto = hasta.isoformat()
        return self.estado.bolas_kg_acum, self.estado.t_acum
    def sembrar_ancla(self, fuente, hasta: pd.Timestamp, dias: int = 3, paso_min: int = 60):
        t = hasta - pd.Timedelta(days=dias)
        self.inicializar_acumulados(fuente, t)
        while t < hasta:
            t2 = min(t + pd.Timedelta(minutes=paso_min), hasta)
            crudo = fuente.leer(self.L, t2 - pd.Timedelta(minutes=VENTANA_MIN), t2)
            crudo7 = fuente.leer(self.L, t2 - pd.Timedelta(minutes=VENTANA_MIN) - pd.Timedelta(days=7), t2)[["recarga_kg", "TPH"]]
            self.puntuar(crudo, publicar_desde=t2, crudo7=crudo7)
            t = t2
        return self.estado
    def _sembrar_ancla_bloque(self, fuente, hasta: pd.Timestamp, dias: int = 10):
        ini = hasta - pd.Timedelta(days=dias)
        crudo = fuente.leer(self.L, ini - pd.Timedelta(minutes=VENTANA_MIN), hasta)
        crudo7 = fuente.leer(self.L, ini - pd.Timedelta(days=7), hasta)[["recarga_kg", "TPH"]]
        crudo = self._preparar(crudo)
        X = variables(crudo, self.pila, self.estado, crudo7)
        estados, M_fin = self.fisica.simular(crudo, X, self.campana, self._M_inicial(crudo, X))
        Z = X.assign(**{c: estados[c] for c in estados.columns})
        cols = self.cols_modelo or self.cfg["modelos"][self.L]["features"]
        valido = X[["lTPH", "lRPM", "lAxb"]].notna().all(axis=1) & (crudo.TPH > 1500) & (crudo.RPM > 6)
        p = pd.Series(np.nan, index=crudo.index)
        p[valido] = self.gb.predict(Z.loc[valido, cols]) + estados.fen_log[valido]
        y = np.log(crudo.ZV.where(self._op(crudo)))
        self.estado.kalman_b, self.estado.kalman_P, self.estado.kalman_hora, self.estado.b_hist = 0.0, 1.0, None, {}
        self.ancla.actualizar(self.estado, (y - p), crudo.index[-1])
        self.estado.M = float(M_fin) if np.isfinite(M_fin) and M_fin > 0 else self.estado.M; self.estado.calentado = True
        self.estado.ultimo_minuto = crudo.index[-1].isoformat()
        self.estado.min_desde_arranque = float(np.nan_to_num(X["min_desde_arranque"].iloc[-1]))
        return self.estado
    def _preparar(self, crudo: pd.DataFrame) -> pd.DataFrame:
        if not self.filtrar_tph or "TPH" not in crudo:
            return crudo
        return al.filtrar(crudo)[0]
    def _op(self, crudo):
        return (crudo.TPH > 1500) & (crudo.RPM > 6) & (crudo.ZV > 50)
    def _M_inicial(self, crudo, X):
        kd, kb, fc = self.fisica.tasas(crudo.iloc[:60], X.iloc[:60], self.campana)
        F = crudo.TPH.iloc[:60].mean(); R = crudo.Retorno.iloc[:60].mean()
        k = np.nanmean(kd + kb)
        return float((F * np.nanmean(fc) + R * self.fisica.rc) / 60 / max(k, 1e-4))
    def guardar(self):
        self.estado.guardar(self.ruta_estado)