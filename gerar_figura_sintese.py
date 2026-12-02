from pathlib import Path
from collections import deque
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error

np.random.seed(42)
SOMA_ALUNOS = 101833

# Localizar raiz do projeto e dataset bruto em data/raw/
raiz_proj = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()

def localizar_raw():
    for base in [raiz_proj, Path.cwd(), Path.cwd().parent]:
        for padrao in ("*.zip", "*.txt"):
            for f in base.rglob(padrao):
                if not any(p in f.parts for p in (".venv", "venv", "env", ".git")) and f.stat().st_size > 1_000_000:
                    return str(f)
    raise FileNotFoundError("Dataset não encontrado em data/raw/.")

df_raw = pd.read_csv(localizar_raw(), sep=";", na_values=["?", "nan", "NaN", ""], low_memory=False)
df_raw.index = pd.to_datetime(df_raw["Date"] + " " + df_raw["Time"], format="%d/%m/%Y %H:%M:%S")
df_raw = df_raw.drop(columns=["Date", "Time"]).sort_index()
for col in df_raw.columns:
    df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

df_raw = df_raw.reindex(pd.date_range(df_raw.index.min(), df_raw.index.max(), freq="1min"))
meses = df_raw.index.to_period("M").unique()
idx_ini = SOMA_ALUNOS % max(1, len(meses) - 18)
df_clean = df_raw.loc[df_raw.index.to_period("M").isin(meses[idx_ini : idx_ini + 18])].interpolate(method="time", limit=60)

# Parte I: Consumo diário e carga basal P10
df_clean["Energia_Wh"] = (df_clean["Global_active_power"] * 1000.0) / 60.0
carga_basal_kw = float(df_clean["Global_active_power"].quantile(0.10))
energia_basal_dia = carga_basal_kw * 24.0
df_diario = df_clean["Energia_Wh"].resample("D").sum(min_count=1200).div(1000.0).to_frame("Energia_kWh")

# Parte II: Assinatura horária (Dia Útil vs. Fim de Semana)
df_h = df_clean[["Global_active_power"]].copy()
df_h["Hora"] = df_h.index.hour
df_h["Tipo"] = np.where(df_h.index.dayofweek >= 5, "Fim de Semana", "Dia Útil")
perfil_hora = df_h.groupby(["Hora", "Tipo"])["Global_active_power"].median().unstack()

# Parte III: Previsão causal TimeSeriesSplit
df_mod = df_diario.copy()
for l in (1, 2, 3, 7):
    df_mod[f"lag_{l}"] = df_mod["Energia_kWh"].shift(l)
df_mod["roll_7"] = df_mod["Energia_kWh"].shift(1).rolling(7, min_periods=5).mean()
df_mod["fds"] = (df_mod.index.dayofweek >= 5).astype(int)
df_mod["mes_sin"] = np.sin(2 * np.pi * df_mod.index.month / 12.0)
df_mod["mes_cos"] = np.cos(2 * np.pi * df_mod.index.month / 12.0)
df_mod = df_mod.dropna()

X, y = df_mod.drop(columns=["Energia_kWh"]), df_mod["Energia_kWh"]
tscv = TimeSeriesSplit(n_splits=5)
pipe = Pipeline([
    ("sc", StandardScaler()),
    ("sel", SelectFromModel(LassoCV(cv=TimeSeriesSplit(n_splits=3), random_state=42, max_iter=10000))),
    ("reg", LinearRegression()),
])
datas_oos, y_real_oos, y_pred_oos, y_base_oos = [], [], [], []
for tr, va in tscv.split(X):
    pipe.fit(X.iloc[tr], y.iloc[tr])
    datas_oos.extend(y.iloc[va].index)
    y_real_oos.extend(y.iloc[va].values)
    y_pred_oos.extend(pipe.predict(X.iloc[va]))
    y_base_oos.extend(X.iloc[va]["lag_1"].values)

mae_modelo = mean_absolute_error(y_real_oos, y_pred_oos)
mae_base = mean_absolute_error(y_real_oos, y_base_oos)

# Parte IV: Replay em tempo real no dia de pico
dia_pico = str(df_clean["Global_active_power"].idxmax().date())
janela = deque(maxlen=120)
soma_w, soma_sq = 0.0, 0.0
ewma = None
alpha = 2.0 / 121.0
ts_d, bruto_d, ewma_d, alm_ts, alm_kw = [], [], [], [], []

for ts, x in zip(df_clean.index, df_clean["Global_active_power"].to_numpy()):
    if np.isnan(x):
        continue
    if len(janela) >= 60:
        mu = soma_w / len(janela)
        std = max(np.sqrt(max(0.0, (soma_sq - soma_w**2 / len(janela)) / (len(janela) - 1))), 0.03)
        z = (x - mu) / std
    else:
        z = 0.0
    if len(janela) == 120:
        ant = janela[0]
        soma_w -= ant
        soma_sq -= ant * ant
    janela.append(x)
    soma_w += x
    soma_sq += x * x
    ewma = x if ewma is None else alpha * x + (1 - alpha) * ewma

    if str(ts.date()) == dia_pico:
        ts_d.append(ts)
        bruto_d.append(x)
        ewma_d.append(ewma)
        if z > 3.5:
            alm_ts.append(ts)
            alm_kw.append(x)

# Construir figura de 4 painéis
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=200)
fig.suptitle(
    "LusoEnergia — Síntese Analítica e Operacional (18 Meses | Grupo 101833)",
    fontsize=14, fontweight="bold", y=0.98
)

ax = axes[0, 0]
ax.plot(df_diario.index, df_diario["Energia_kWh"], color="#1f618d", linewidth=1.1, label="Consumo Diário (kWh)")
ax.axhline(energia_basal_dia, color="#c0392b", linestyle="--", linewidth=1.5, label=f"Carga Basal P10 ({energia_basal_dia:.2f} kWh/dia)")
ax.set_title("A. Parte I — Sazonalidade Anual & Carga Basal", fontsize=11, fontweight="bold", loc="left")
ax.set_ylabel("Energia (kWh/dia)")
ax.legend(loc="upper right", frameon=True, fontsize=8.5)

ax = axes[0, 1]
ax.plot(perfil_hora.index, perfil_hora["Dia Útil"], marker="o", markersize=4, color="#2980b9", linewidth=1.8, label="Dia Útil (Mediana)")
ax.plot(perfil_hora.index, perfil_hora["Fim de Semana"], marker="s", markersize=4, color="#e67e22", linewidth=1.8, label="Fim de Semana (Mediana)")
ax.axvspan(0, 8, color="#27ae60", alpha=0.08, label="Horário Vazio (22h–08h)")
ax.axvspan(22, 23, color="#27ae60", alpha=0.08)
ax.set_title("B. Parte II — Perfis de Rotina Horária (PCA)", fontsize=11, fontweight="bold", loc="left")
ax.set_ylabel("Potência Mediana (kW)")
ax.set_xlabel("Hora do Dia")
ax.set_xticks(range(0, 24, 3))
ax.legend(loc="upper left", frameon=True, fontsize=8.5)

ax = axes[1, 0]
ax.plot(datas_oos, y_real_oos, color="#2c3e50", linewidth=1.2, alpha=0.85, label="Consumo Real (kWh)")
ax.plot(datas_oos, y_pred_oos, color="#e67e22", linestyle="--", linewidth=1.3, label=f"Modelo LassoCV (MAE = {mae_modelo:.2f} kWh)")
ax.plot(datas_oos, y_base_oos, color="#95a5a6", linestyle=":", linewidth=1.0, alpha=0.7, label=f"Baseline Ontem (MAE = {mae_base:.2f} kWh)")
ax.set_title("C. Parte III — Previsão Causal (TimeSeriesSplit)", fontsize=11, fontweight="bold", loc="left")
ax.set_ylabel("Energia (kWh/dia)")
ax.legend(loc="upper right", frameon=True, fontsize=8.5)

ax = axes[1, 1]
ax.plot(ts_d, bruto_d, color="#95a5a6", alpha=0.6, linewidth=0.9, label="Leitura ao Minuto (kW)")
ax.plot(ts_d, ewma_d, color="#d35400", linewidth=1.8, label="Tendência Online (EWMA)")
if alm_ts:
    ax.scatter(alm_ts, alm_kw, color="#c0392b", s=40, zorder=5, label=f"Alarme Pico (Z > 3.5 | n={len(alm_ts)})")
ax.set_title(f"D. Parte IV — Sala de Controlo em Tempo Real ({dia_pico})", fontsize=11, fontweight="bold", loc="left")
ax.set_ylabel("Potência Ativa (kW)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.legend(loc="upper left", frameon=True, fontsize=8.5)

plt.tight_layout(rect=[0, 0, 1, 0.95])
pasta_reports = raiz_proj / "reports"
pasta_reports.mkdir(exist_ok=True)
caminho_saida = pasta_reports / "figura_sintese_lusoenergia.png"
plt.savefig(caminho_saida, dpi=200)
print("Imagem guardada em:", caminho_saida.resolve())