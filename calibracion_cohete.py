"""
Laboratorio MEC172 - Calibracion del modelo del cohete de agua
Modelo de tres tramos (RK4) del laboratorio anterior + comparacion y ajuste de CD e Isp.

Estado: y = [v, theta, x, y, s]   (m/s, rad, m, m, m)
Tramos: (a) guia de lanzamiento (theta = theta0, constante)
        (b) fuera de la guia con empuje
        (c) vuelo libre (sin empuje) hasta y < 0

Uso en Google Colab: pegar el archivo completo en una celda y ejecutar.
Requiere numpy y matplotlib.
"""
import os
import json
import numpy as np
import matplotlib
try:
    get_ipython()
    EN_NOTEBOOK = True
except NameError:
    EN_NOTEBOOK = False
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    OUT = os.path.dirname(os.path.abspath(__file__))
except NameError:
    OUT = os.getcwd()

# ---------------------------------------------------------------------------
# DATOS
# ---------------------------------------------------------------------------
G0 = 9.81                      # gravedad [m/s^2]
RHO = 1.225                    # densidad del aire [kg/m^3]
RHO_W = 1000.0                 # densidad del agua [kg/m^3]
TH0 = np.radians(45.0)         # angulo de lanzamiento
P_MAN = 60 * 6894.757          # presion manometrica: 60 psi [Pa]

MW = 0.600                     # masa de agua REAL del lanzamiento: 600 mL [kg]
MF = 0.200                     # masa vacia [kg]
D_MAX = 0.100                  # diametro maximo [m]
D_TOB = 0.020                  # diametro de salida de la tobera [m]
LG = 0.50                      # longitud de la guia [m]

CD_RANGO = (0.40, 0.55, 0.66)  # coeficiente de arrastre (min, central, max)
ISP_RANGO = (1.2, 1.6, 2.0)    # impulso especifico efectivo [s] (min, central, max)
ISP_MAX_TEORICO = np.sqrt(2 * P_MAN / RHO_W) / G0     # cota superior, ~2.93 s

A = np.pi * D_MAX**2 / 4       # area frontal [m^2]
AT = np.pi * D_TOB**2 / 4      # area de la tobera [m^2]
M0 = MF + MW                   # masa inicial [kg]


# ---------------------------------------------------------------------------
# MODELO Y SIMULACION
# ---------------------------------------------------------------------------
def simular(cd, isp, h=1e-3, th0=TH0, lg=LG, hist=False):
    """Integra la trayectoria con RK4 y devuelve un diccionario de resultados."""
    mdot = RHO_W * AT * isp * G0          # gasto masico de agua [kg/s]
    tq = MW / mdot                        # tiempo de quemado [s]

    def masa(t):
        return M0 - mdot * t if t <= tq else MF

    def empuje(t):
        return isp * G0 * mdot if t <= tq else 0.0

    def f_guia(t, y):
        """Tramo (a): theta constante, solo avanza a lo largo de la guia."""
        v = y[0]
        m = masa(t)
        k = RHO * A * cd / (2 * m)
        dv = -G0 * np.sin(th0) - k * v**2 + empuje(t) / m
        return np.array([dv, 0.0, v * np.cos(th0), v * np.sin(th0), v])

    def f_libre(t, y):
        """Tramos (b) y (c): sistema completo."""
        v, th = y[0], y[1]
        m = masa(t)
        k = RHO * A * cd / (2 * m)
        dv = -G0 * np.sin(th) - k * v**2 + empuje(t) / m
        dth = -G0 * np.cos(th) / v
        return np.array([dv, dth, v * np.cos(th), v * np.sin(th), v])

    def rk4(f, t, y):
        """Un paso de Runge-Kutta de 4.o orden."""
        k1 = f(t, y)
        k2 = f(t + h / 2, y + h / 2 * k1)
        k3 = f(t + h / 2, y + h / 2 * k2)
        k4 = f(t + h, y + h * k3)
        return y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    t, y = 0.0, np.array([0.0, th0, 0.0, 0.0, 0.0])
    T, Y = [t], [y.copy()]

    # (a) Tramo en la guia: hasta recorrer lg (interpolacion lineal de la salida)
    while y[4] < lg:
        yp, tp = y.copy(), t
        y = rk4(f_guia, t, y)
        t += h
        if y[4] >= lg:
            fr = (lg - yp[4]) / (y[4] - yp[4])
            y = yp + fr * (y - yp)
            t = tp + fr * h
        T.append(t)
        Y.append(y.copy())
    t_guia, v_guia = t, y[0]

    # (b) y (c) Fuera de la guia: hasta que la altura sea negativa
    while t < 120:
        yp, tp = y.copy(), t
        y = rk4(f_libre, t, y)
        t += h
        if y[3] < 0:
            fr = (0 - yp[3]) / (y[3] - yp[3])
            y = yp + fr * (y - yp)
            t = tp + fr * h
            T.append(t)
            Y.append(y.copy())
            break
        T.append(t)
        Y.append(y.copy())

    Y = np.array(Y)
    res = dict(t_vuelo=t, alcance=y[2], hmax=Y[:, 3].max(), tq=tq, mdot=mdot,
               empuje=isp * G0 * mdot, t_guia=t_guia, v_guia=v_guia,
               v_max=Y[:, 0].max(), v_imp=y[0])
    if hist:
        res.update(T=np.array(T), Y=Y)
    return res


def guardar(fig, nombre):
    """Guarda la figura y, en Colab, tambien la muestra."""
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, nombre), dpi=160)
    plt.show() if EN_NOTEBOOK else plt.close(fig)


# ---------------------------------------------------------------------------
# DATOS EXPERIMENTALES (3 lanzamientos) Y PREDICCION ORIGINAL
# ---------------------------------------------------------------------------
T_EXP = np.array([3.53, 3.10, 4.00])         # tiempo de vuelo [s]
X_EXP = np.array([74.00, 63.64, 81.02])      # distancia horizontal [m]
T_MED, X_MED = T_EXP.mean(), X_EXP.mean()

PRED = dict(t=3.99, x=61.85, t_rng=(3.01, 4.97), x_rng=(38.8, 92.2),
            cd=0.55, isp=1.6, mw=1.833)      # predicción tal como se entrego


def err(mod, exp):
    """Error relativo [%]."""
    return abs(mod - exp) / exp * 100


# ---------------------------------------------------------------------------
# PROGRAMA PRINCIPAL
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    H = 1e-3
    print(f"Experimental: t = {T_MED:.3f} s ({T_EXP.min()}-{T_EXP.max()}) | "
          f"x = {X_MED:.2f} m ({X_EXP.min()}-{X_EXP.max()})")
    cv_t = T_EXP.std(ddof=1) / T_MED * 100
    cv_x = X_EXP.std(ddof=1) / X_MED * 100
    print(f"Dispersion (desv. est./promedio): tiempo {cv_t:.1f} %, distancia {cv_x:.1f} %")
    print(f"Error de la prediccion original: tiempo {err(PRED['t'], T_MED):.1f} %, "
          f"distancia {err(PRED['x'], X_MED):.1f} %")

    # --- 1. Modelo con las condiciones reales y parametros centrales ---
    base = simular(CD_RANGO[1], ISP_RANGO[1], h=H)
    print(f"\nCondiciones reales (0.6 kg de agua), CD = {CD_RANGO[1]}, Isp = {ISP_RANGO[1]} s: "
          f"t = {base['t_vuelo']:.3f} s | x = {base['alcance']:.2f} m | "
          f"tq = {base['tq']:.3f} s")

    # --- 2. Barrido de CD e Isp ---
    cds = np.arange(0.30, 0.801, 0.02)
    isps = np.arange(1.0, 2.501, 0.04)
    E = np.zeros((len(cds), len(isps)))
    TT = np.zeros_like(E)
    XX = np.zeros_like(E)
    for i, cd in enumerate(cds):
        for j, isp in enumerate(isps):
            r = simular(cd, isp, h=2e-3)
            TT[i, j], XX[i, j] = r["t_vuelo"], r["alcance"]
            E[i, j] = np.hypot(err(r["t_vuelo"], T_MED), err(r["alcance"], X_MED))
    i0, j0 = np.unravel_index(E.argmin(), E.shape)
    print(f"\nMejor par del barrido amplio: CD = {cds[i0]:.2f}, Isp = {isps[j0]:.2f} s "
          f"(error combinado {E[i0, j0]:.2f} %)")

    # Barrido fino dentro de los rangos de la prediccion
    cds_f = np.arange(CD_RANGO[0], CD_RANGO[2] + 1e-9, 0.01)
    isps_f = np.arange(ISP_RANGO[0], ISP_RANGO[2] + 1e-9, 0.02)
    Ef = np.zeros((len(cds_f), len(isps_f)))
    for i, cd in enumerate(cds_f):
        for j, isp in enumerate(isps_f):
            r = simular(cd, isp, h=2e-3)
            Ef[i, j] = np.hypot(err(r["t_vuelo"], T_MED), err(r["alcance"], X_MED))
    i1, j1 = np.unravel_index(Ef.argmin(), Ef.shape)
    cd_aj, isp_aj = cds_f[i1], isps_f[j1]
    aj = simular(cd_aj, isp_aj, h=H, hist=True)
    print(f"Mejor par dentro de los rangos: CD = {cd_aj:.3f}, Isp = {isp_aj:.2f} s -> "
          f"t = {aj['t_vuelo']:.3f} s ({err(aj['t_vuelo'], T_MED):.2f} %), "
          f"x = {aj['alcance']:.2f} m ({err(aj['alcance'], X_MED):.2f} %)")
    print(f"  tq = {aj['tq']:.3f} s | T = {aj['empuje']:.1f} N | hmax = {aj['hmax']:.2f} m | "
          f"v_max = {aj['v_max']:.1f} m/s | v_imp = {aj['v_imp']:.1f} m/s")

    # --- 3. Robustez: un parametro a la vez desde el par ajustado ---
    print("\nSensibilidad desde el par ajustado:")
    for cd in (CD_RANGO[0], cd_aj, CD_RANGO[2]):
        r = simular(cd, isp_aj, h=H)
        print(f"  CD = {cd:.3f} (Isp = {isp_aj:.2f}): t = {r['t_vuelo']:.3f} s | "
              f"x = {r['alcance']:.2f} m")
    for isp in (ISP_RANGO[0], isp_aj, ISP_RANGO[2]):
        r = simular(cd_aj, isp, h=H)
        print(f"  Isp = {isp:.2f} (CD = {cd_aj:.3f}): t = {r['t_vuelo']:.3f} s | "
              f"x = {r['alcance']:.2f} m")

    # --- 4. Soluciones que reproducen cada variable por separado ---
    print("\nPares (CD, Isp) con error < 2 % en ambas variables (barrido amplio):")
    ok = [(cds[i], isps[j]) for i in range(len(cds)) for j in range(len(isps))
          if err(TT[i, j], T_MED) < 2 and err(XX[i, j], X_MED) < 2]
    print(f"  {len(ok)} pares", (min(p[0] for p in ok), max(p[0] for p in ok),
                                 min(p[1] for p in ok), max(p[1] for p in ok)) if ok else "")

    # --- 5. Figuras ---
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    cs = ax.contourf(isps, cds, E, levels=[0, 2, 5, 10, 20, 40, 80, 200], cmap="viridis_r")
    fig.colorbar(cs, label="Error combinado [%]")
    ax.plot(isps[j0], cds[i0], "w*", ms=13, label="Mínimo del barrido amplio")
    ax.plot(isp_aj, cd_aj, "r^", ms=9, label="Par ajustado (dentro de rangos)")
    ax.add_patch(plt.Rectangle((ISP_RANGO[0], CD_RANGO[0]), ISP_RANGO[2] - ISP_RANGO[0],
                               CD_RANGO[2] - CD_RANGO[0], fill=False, ec="w", ls="--"))
    ax.set_xlabel("Isp [s]")
    ax.set_ylabel("CD")
    ax.set_title("Error combinado respecto al promedio experimental")
    ax.legend(loc="upper right", fontsize=8)
    guardar(fig, "fig_error_calibracion.png")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(aj["Y"][:, 2], aj["Y"][:, 3], "b-", lw=2, label="Modelo ajustado")
    ax.axvline(X_MED, color="k", ls="--", lw=1, label=f"Distancia experimental ({X_MED:.1f} m)")
    ax.axvspan(X_EXP.min(), X_EXP.max(), color="gray", alpha=0.2, label="Rango experimental")
    ax.set_xlabel("Distancia horizontal x [m]")
    ax.set_ylabel("Altura y [m]")
    ax.set_title("Trayectoria del modelo ajustado")
    ax.grid(alpha=0.4)
    ax.legend()
    guardar(fig, "fig_trayectoria_ajustada.png")


    # --- 6. Detalle del par del barrido amplio (fuera de rangos) ---
    am = simular(cds[i0], isps[j0], h=H)
    print(f"\nPar amplio: t = {am['t_vuelo']:.3f} s ({err(am['t_vuelo'], T_MED):.1f} %), "
          f"x = {am['alcance']:.2f} m ({err(am['alcance'], X_MED):.1f} %), "
          f"T = {am['empuje']:.1f} N, "
          f"tq = {am['tq']:.3f} s")
    print(f"Impulso del agua (Isp*g0*mw): rango = {ISP_RANGO[2]*G0*MW:.1f} N s, "
          f"amplio = {isps[j0]*G0*MW:.1f} N s, cota teorica = {ISP_MAX_TEORICO*G0*MW:.1f} N s")

    # --- 7. Hipotesis: angulo real menor ---
    print("\nHIPOTESIS DE ANGULO (mejor par dentro de rangos y del barrido amplio):")
    for th in (40.0, 42.5, 45.0):
        mejor_r, mejor_a = None, None
        for cd in cds:
            for isp in isps:
                r = simular(cd, isp, h=2e-3, th0=np.radians(th))
                e = np.hypot(err(r["t_vuelo"], T_MED), err(r["alcance"], X_MED))
                if mejor_a is None or e < mejor_a[0]:
                    mejor_a = (e, cd, isp, r["t_vuelo"], r["alcance"])
                if (CD_RANGO[0] <= cd <= CD_RANGO[2] and ISP_RANGO[0] <= isp <= ISP_RANGO[2]
                        and (mejor_r is None or e < mejor_r[0])):
                    mejor_r = (e, cd, isp, r["t_vuelo"], r["alcance"])
        print(f"  {th:4.1f} deg | rangos: e={mejor_r[0]:.1f} % CD={mejor_r[1]:.2f} "
              f"Isp={mejor_r[2]:.2f} t={mejor_r[3]:.2f} x={mejor_r[4]:.1f}")
        print(f"           | amplio: e={mejor_a[0]:.1f} % CD={mejor_a[1]:.2f} "
              f"Isp={mejor_a[2]:.2f} t={mejor_a[3]:.2f} x={mejor_a[4]:.1f}")

    # --- 8. Efecto de la masa de agua (misma simulacion, parametros centrales) ---
    print("\nEFECTO DE LA MASA DE AGUA (CD = 0.55, Isp = 1.6 s):")
    for mw in (0.6, 1.0, 1.5, 1.833):
        MW_ = mw
        globals()["MW"] = MW_
        globals()["M0"] = MF + MW_
        r = simular(CD_RANGO[1], ISP_RANGO[1], h=H)
        print(f"  mw = {mw:5.3f} kg: t = {r['t_vuelo']:.2f} s | x = {r['alcance']:.1f} m")
    globals()["MW"] = 0.600
    globals()["M0"] = MF + 0.600

    # --- 9. Figura: prediccion vs experimento ---
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, (nombre, pc, pr, ex, er, u) in zip(ax, [
            ("Tiempo de vuelo", PRED["t"], PRED["t_rng"], T_EXP,
             (T_EXP.min(), T_EXP.max()), "s"),
            ("Distancia horizontal", PRED["x"], PRED["x_rng"], X_EXP,
             (X_EXP.min(), X_EXP.max()), "m")]):
        a.errorbar([0], [pc], yerr=[[pc - pr[0]], [pr[1] - pc]], fmt="o", color="tab:blue",
                   capsize=8, ms=8, label="Predicción (central y rango)")
        a.errorbar([1], [ex.mean()], yerr=[[ex.mean() - er[0]], [er[1] - ex.mean()]], fmt="s",
                   color="tab:red", capsize=8, ms=8, label="Experimental (promedio y rango)")
        a.scatter([1] * 3, ex, color="tab:red", alpha=0.4, zorder=3)
        a.set_xlim(-0.6, 1.6)
        a.set_xticks([0, 1])
        a.set_xticklabels(["Predicción", "Experimental"])
        a.set_ylabel(f"{nombre} [{u}]")
        a.grid(alpha=0.4)
    ax[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Predicción frente a resultados experimentales")
    guardar(fig, "fig_pred_vs_exp.png")

    res = dict(T_MED=T_MED, X_MED=X_MED, cv_t=cv_t, cv_x=cv_x, base=base,
               amplio=dict(cd=cds[i0], isp=isps[j0], e=E[i0, j0]),
               aj={k: float(v) for k, v in aj.items() if k not in ("T", "Y")},
               cd_aj=cd_aj, isp_aj=isp_aj)
    with open(os.path.join(OUT, "resultados_calibracion.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
