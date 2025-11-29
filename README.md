# Verificação dos Pressupostos de Modelos Lineares

Este projeto contém um script em Python para análise dos pressupostos de modelos lineares, utilizando dados simulados e as principais bibliotecas estatísticas.

## Funcionalidades
- Geração de dados simulados para diferentes tratamentos
- Ajuste de modelo linear (ANOVA) usando `statsmodels`
- Teste de normalidade dos resíduos (Shapiro-Wilk)
- Teste de homogeneidade de variâncias (Levene)
- Teste de independência dos resíduos (Durbin-Watson)
- Visualização dos resíduos e Q-Q plot

## Requisitos
- Python 3.11+
- Bibliotecas:
  - numpy
  - pandas
  - matplotlib
  - seaborn
  - scipy
  - statsmodels

## Como executar
1. Instale as dependências:
   ```
   pip install numpy pandas matplotlib seaborn scipy statsmodels
   ```
2. Execute o script principal:
   ```
   python modelo_linear_pressupostos.py
   ```

## Saídas
- Resultados dos testes estatísticos no terminal
- Gráficos salvos como arquivos PNG na pasta do projeto

## Autor
Projeto de exemplo para análise estatística e verificação dos pressupostos de modelos lineares em Python.