import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---------------------------------------------------------
# 0. Preparar o caminho e carregar a base de dados
# ---------------------------------------------------------
pasta_atual = os.path.dirname(os.path.abspath(__file__))
caminho_ficheiro = os.path.join(pasta_atual, "vehicles.csv")

print("A carregar os dados dos veículos...")
df = pd.read_csv(caminho_ficheiro, low_memory=False)

# Selecionar apenas as colunas relevantes para esta análise
colunas = ['make', 'model', 'year', 'comb08', 'cylinders', 'VClass', 'fuelType']
df = df[colunas].copy()

# Tratamento básico: preencher cilindros nulos com 0 (ex: carros elétricos)
df['cylinders'] = df['cylinders'].fillna(0)

print("\nPrimeiras linhas da base de dados:")
print(df.head())


# ---------------------------------------------------------
# 1. Distribuição de Frequências (Variáveis Categóricas)
# ---------------------------------------------------------
print("\n--- 1. Distribuição de Frequências ---")

# Frequência Absoluta para a Classe do Veículo (VClass) - Top 10 para facilitar leitura
vclass_freq = df["VClass"].value_counts().head(10)
print("\nFrequência Absoluta (Top 10) - Classe do Veículo (VClass):")
print(vclass_freq)

# Frequência Relativa (%) para a Classe do Veículo
vclass_relative = df["VClass"].value_counts(normalize=True).head(10) * 100
print("\nFrequência Relativa (%) (Top 10) - VClass:")
print(vclass_relative)

# Frequência Cumulativa (%) para a Classe do Veículo
vclass_cumulative = vclass_relative.cumsum()
print("\nFrequência Cumulativa (%) - VClass:")
print(vclass_cumulative)

# Gráfico de Barras para VClass
plt.figure(figsize=(10, 5))
vclass_freq.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title("Distribuição de Frequência por Classe de Veículo (Top 10)")
plt.xlabel("Classe do Veículo")
plt.ylabel("Contagem")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# Gráfico Circular (Pie chart) para o Tipo de Combustível (Top 5)
plt.figure(figsize=(6, 6))
df["fuelType"].value_counts().head(5).plot.pie(autopct='%1.1f%%', startangle=90, cmap='Set3')
plt.title("Distribuição do Tipo de Combustível (Top 5)")
plt.ylabel('') # Esconde a label do eixo Y para ficar mais limpo
plt.tight_layout()
plt.show()


# ---------------------------------------------------------
# 2. Tendência Central e Dispersão (Variáveis Quantitativas)
# ---------------------------------------------------------
print("\n--- 2. Tendência Central e Dispersão ---")

# Vamos analisar a Eficiência (comb08) e os Cilindros (cylinders)
variaveis_quantitativas = ["comb08", "cylinders"]

for col in variaveis_quantitativas:
    print(f"\nEstatísticas Descritivas para {col}:")
    print(f"Média: {df[col].mean():.2f}")
    print(f"Mediana: {df[col].median():.2f}")
    print(f"Moda: {df[col].mode()[0]:.2f}")
    print(f"Amplitude (Range): {df[col].max() - df[col].min():.2f}")
    print(f"Variância: {df[col].var():.2f}")
    print(f"Desvio Padrão: {df[col].std():.2f}")
    
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    print(f"Intervalo Interquartil (IQR): {Q3 - Q1:.2f}")

    # Histograma
    plt.figure(figsize=(8, 4))
    sns.histplot(df[col], bins=30, kde=True, color='purple')
    plt.title(f"Histograma de {col}")
    plt.xlabel(col)
    plt.ylabel("Frequência")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

    # Boxplot
    plt.figure(figsize=(8, 2))
    sns.boxplot(x=df[col], color='lightgreen')
    plt.title(f"Boxplot de {col}")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# 3. Comparar Média vs Mediana (Dados Assimétricos)
# ---------------------------------------------------------
print("\n--- 3. Comparação Média vs Mediana ---")
print("\nMédia vs. Mediana - Eficiência (comb08)")
print(f"Média Eficiência: {df['comb08'].mean():.2f} MPG")
print(f"Mediana Eficiência: {df['comb08'].median():.2f} MPG")


# ---------------------------------------------------------
# 4. Análise Bivariada
# ---------------------------------------------------------
print("\n--- 4. Análise Bivariada ---")

# 4.1 Categórica vs Quantitativa: Agrupar Eficiência (comb08) por Tipo de Combustível
# Filtrar apenas o Top 5 de combustíveis para o output ficar percetível
top_fuels = df['fuelType'].value_counts().head(5).index
df_top_fuels = df[df['fuelType'].isin(top_fuels)]

eficiencia_por_combustivel = df_top_fuels.groupby("fuelType")["comb08"].describe()
print("\nEstatísticas de Eficiência (comb08) por Tipo de Combustível:")
print(eficiencia_por_combustivel)

# Boxplot de Eficiência por Combustível
plt.figure(figsize=(10, 5))
sns.boxplot(x="fuelType", y="comb08", data=df_top_fuels, palette="Set2")
plt.title("Distribuição da Eficiência (comb08) por Tipo de Combustível")
plt.xlabel("Tipo de Combustível")
plt.ylabel("Eficiência (MPG)")
plt.xticks(rotation=45)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# 4.2 Duas Quantitativas: Correlação e Scatter plot (Cilindros vs Eficiência)
corr = df[["cylinders", "comb08"]].corr().iloc[0, 1]
print(f"\nCorrelação entre Cilindros e Eficiência (comb08): {corr:.2f}")

plt.figure(figsize=(8, 5))
sns.scatterplot(x="cylinders", y="comb08", data=df, alpha=0.3, color='darkred')
plt.title("Relação entre Número de Cilindros e Eficiência")
plt.xlabel("Número de Cilindros")
plt.ylabel("Eficiência (comb08 - MPG)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()