import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.formula.api import ols
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------
# Exemplo prático: Verificação dos pressupostos de modelos lineares
# -------------------------------------------------------------

# Gerando dados simulados para o exemplo (equivalente ao set.seed(123) e data.frame em R)
np.random.seed(123)
n = 10
dados = pd.DataFrame({
    'tratamento': np.repeat(['A', 'B', 'C', 'D'], n),
    'y': np.concatenate([
        np.random.normal(10, 1, n),
        np.random.normal(12, 1.2, n),
        np.random.normal(14, 1, n),
        np.random.normal(15, 1.5, n)
    ])
})

# Ajuste do modelo linear (equivalente ao lm(y ~ tratamento, data = dados) em R)
# Usamos OLS (Ordinary Least Squares) com a notação de fórmula
modelo = ols('y ~ C(tratamento)', data=dados).fit()

print("-------------------------------------------------------------")
print("Sumário do Modelo Linear (ANOVA)")
print("-------------------------------------------------------------")
print(modelo.summary())

# -------------------------------------------------------------
# 1. NORMALIDADE DOS RESÍDUOS
# -------------------------------------------------------------
# Equivalente ao shapiro.test(residuals(modelo)) em R
residuos = modelo.resid
shapiro_test = stats.shapiro(residuos)

print("\n-------------------------------------------------------------")
print("1. NORMALIDADE DOS RESÍDUOS (Teste de Shapiro-Wilk)")
print("-------------------------------------------------------------")
print(f"Estatística W: {shapiro_test.statistic:.4f}")
print(f"Valor p: {shapiro_test.pvalue:.4f}")

# Interpretação: Se o valor p for > 0.05, não rejeitamos H0 (os resíduos são normalmente distribuídos)

# -------------------------------------------------------------
# 2. HOMOGENEIDADE DE VARIÂNCIAS (HOMOCEDASTICIDADE)
# -------------------------------------------------------------
# Equivalente ao teste de Levene (do pacote car em R)
# O teste de Levene é mais robusto para desvios da normalidade.
# Em Python, usamos o teste de Bartlett ou Levene do scipy.stats.
# O teste de Levene é preferível.

grupos = [dados['y'][dados['tratamento'] == t] for t in dados['tratamento'].unique()]
levene_test = stats.levene(*grupos, center='median') # center='median' é o padrão de Levene

print("\n-------------------------------------------------------------")
print("2. HOMOGENEIDADE DE VARIÂNCIAS (Teste de Levene)")
print("-------------------------------------------------------------")
print(f"Estatística W: {levene_test.statistic:.4f}")
print(f"Valor p: {levene_test.pvalue:.4f}")

# Interpretação: Se o valor p for > 0.05, não rejeitamos H0 (as variâncias são homogêneas)

# -------------------------------------------------------------
# 3. INDEPENDÊNCIA DOS RESÍDUOS
# -------------------------------------------------------------
# Equivalente ao teste de Durbin-Watson (do pacote car em R)
# O statsmodels já calcula a estatística Durbin-Watson e a inclui no summary().
# Para um teste formal, podemos usar a função durbin_watson.

dw_stat = sm.stats.durbin_watson(residuos)

print("\n-------------------------------------------------------------")
print("3. INDEPENDÊNCIA DOS RESÍDUOS (Estatística Durbin-Watson)")
print("-------------------------------------------------------------")
print(f"Estatística Durbin-Watson: {dw_stat:.4f}")

# Interpretação: Valores próximos de 2 indicam ausência de autocorrelação.
# Valores próximos de 0 indicam autocorrelação positiva.
# Valores próximos de 4 indicam autocorrelação negativa.

# -------------------------------------------------------------
# 4. VISUALIZAÇÕES (Equivalente ao ggplot2 e performance em R)
# -------------------------------------------------------------

# Gráfico Q-Q (Normalidade)
sm.qqplot(residuos, line='s')
plt.title('Gráfico Q-Q dos Resíduos (Normalidade)')
plt.savefig('qq_plot.png')
plt.close()

# Gráfico de Resíduos vs. Valores Ajustados (Homocedasticidade e Linearidade)
fig_resid = plt.figure(figsize=(10, 6))
sns.residplot(x=modelo.fittedvalues, y=residuos, lowess=True, line_kws={'color': 'red', 'lw': 1})
plt.xlabel('Valores Ajustados')
plt.ylabel('Resíduos Padronizados')
plt.title('Resíduos vs. Valores Ajustados (Homocedasticidade)')
fig_resid.savefig('resid_vs_fitted.png')
plt.close(fig_resid)

# Histograma dos Resíduos (Normalidade)
fig_hist = plt.figure(figsize=(8, 5))
sns.histplot(residuos, kde=True)
plt.title('Histograma dos Resíduos')
plt.xlabel('Resíduos')
fig_hist.savefig('histogram.png')
plt.close(fig_hist)
