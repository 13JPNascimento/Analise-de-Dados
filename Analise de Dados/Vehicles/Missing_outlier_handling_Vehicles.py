import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Carregar a base de dados
caminho_base = os.path.dirname(os.path.abspath(__file__))
caminho_csv = os.path.join(caminho_base, "vehicles.csv")

df = pd.read_csv(caminho_csv, low_memory=False)

# Vamos focar-nos nas colunas mais importantes
df = df[['make', 'model', 'year', 'comb08', 'cylinders']].copy()

print("--- Valores Nulos ANTES da limpeza ---")
print(df.isnull().sum())

# 2. Tratamento de Valores Nulos (Missing Values)
# Carros elétricos/rotativos muitas vezes não têm cilindros preenchidos. Preenchemos com 0.
df['cylinders'] = df['cylinders'].fillna(0)

print("\n--- Valores Nulos APÓS tratamento ---")
print(df.isnull().sum())

# 3. Boxplot ANTES do tratamento de Outliers
plt.figure(figsize=(10, 4))
sns.boxplot(x=df["comb08"], color='orange')
plt.title("Boxplot: Eficiência (comb08) ANTES do tratamento de Outliers")
plt.xlabel("Eficiência (MPG)")
plt.show()

# 4. Tratamento de Outliers usando o Método IQR na coluna 'comb08'
Q1 = df['comb08'].quantile(0.25)
Q3 = df['comb08'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print(f"\nLimites Calculados (IQR) para comb08: Mínimo={lower_bound}, Máximo={upper_bound}")

# Aplicar o "Capping" (Clipping) - Valores acima do limite máximo passam a ser iguais ao limite máximo
df['comb08'] = df['comb08'].clip(lower=lower_bound, upper=upper_bound)

# 5. Boxplot DEPOIS do tratamento
plt.figure(figsize=(10, 4))
sns.boxplot(x=df["comb08"], color='lightgreen')
plt.title("Boxplot: Eficiência (comb08) DEPOIS do tratamento (Capping)")
plt.xlabel("Eficiência (MPG)")
plt.show()

# 6. Guardar a base de dados limpa
caminho_guardar = os.path.join(caminho_base, "vehicles_cleaned.csv")
df.to_csv(caminho_guardar, index=False)
print(f"\nBase de dados limpa guardada com sucesso em:\n{caminho_guardar}")