import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os # Adicionado para resolver o problema de diretório

# Descobre a pasta exata onde este script está guardado e cria o caminho dinâmico para o CSV
pasta_atual = os.path.dirname(os.path.abspath(__file__))
caminho_ficheiro = os.path.join(pasta_atual, "vehicles.csv")

# 1. Carregamento e Limpeza (Data Preparation)
# Atualizado para usar o caminho_ficheiro em vez de apenas "vehicles.csv"
df = pd.read_csv(caminho_ficheiro, low_memory=False)

# Selecionando apenas as colunas que nos interessam para não sobrecarregar a memória
cols_to_keep = ['id', 'make', 'model', 'year', 'comb08', 'VClass', 'fuelType']
df = df[cols_to_keep]

# Removendo valores nulos em colunas críticas
df = df.dropna(subset=['comb08', 'make'])

# Para o gráfico não ficar poluído, vamos filtrar as 10 marcas com mais modelos
# CORREÇÃO: Alterado de .n_index para .index
top_makes = df['make'].value_counts().index[:10]
df_filtered = df[df['make'].isin(top_makes)]

# **2. Integração de Dados** # Simulando o merge do seu código original (usando o mesmo DF para exemplo)
merged_df = pd.merge(df_filtered, df_filtered[['id', 'fuelType']], on="id", how="inner")

# **3. Estatísticas Descritivas**
print("Resumo Estatístico (Consumo MPG):")
print(merged_df['comb08'].describe())

# **4. Análise Exploratória (EDA)**
# Agregando por Marca (Substituindo 'Region')
make_summary = merged_df.groupby("make").agg(
    Avg_MPG=("comb08", "mean"),
    Max_MPG=("comb08", "max"),
    Vehicle_Count=("id", "count")
).reset_index().sort_values(by="Avg_MPG", ascending=False)

print("\nResumo por Marca (Top 10):")
print(make_summary)

# **5. Visualização de Dados**

# 5.1 Distribuição de Consumo (Histograma)
plt.figure(figsize=(8, 5))
plt.hist(merged_df["comb08"], bins=30, color='skyblue', edgecolor="black")
plt.xlabel("Milhas por Galão (MPG)")
plt.ylabel("Frequência")
plt.title("Distribuição da Eficiência de Combustível")
plt.show()

# 5.2 Média de MPG por Marca (Bar Chart)
plt.figure(figsize=(10, 6))
sns.barplot(data=make_summary, x="make", y="Avg_MPG", palette="viridis")
plt.xticks(rotation=45)
plt.title("Média de Eficiência (MPG) por Marca")
plt.show()

# 5.3 Box Plot: Eficiência por Classe de Veículo (Relationship)
plt.figure(figsize=(12, 6))
# Filtrando as classes mais comuns para o gráfico
# CORREÇÃO: Alterado de .n_index para .index
common_classes = merged_df['VClass'].value_counts().index[:5]
sns.boxplot(data=merged_df[merged_df['VClass'].isin(common_classes)], x="VClass", y="comb08")
plt.xticks(rotation=30)
plt.title("Distribuição de MPG por Classe de Veículo")
plt.show()