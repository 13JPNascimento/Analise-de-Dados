import pandas as pd
import matplotlib.pyplot as plt
import os

# 1. Preparar o caminho e carregar a base de dados
caminho_base = os.path.dirname(os.path.abspath(__file__))
caminho_csv = os.path.join(caminho_base, "vehicles.csv")

print("A carregar os dados dos veículos...")
df = pd.read_csv(caminho_csv, low_memory=False)

# Selecionar apenas algumas colunas para facilitar a análise
colunas = ['make', 'model', 'year', 'comb08', 'cylinders', 'fuelType1']
df = df[colunas]

# 2. Visualizar as primeiras linhas
print("\n--- Primeiras 5 linhas do Dataset ---")
print(df.head())

# 3. Informação geral da base de dados
print("\n--- Informação Geral ---")
df.info()

# 4. Estatísticas descritivas (médias, mínimos, máximos)
print("\n--- Estatísticas Descritivas ---")
print(df.describe())

# 5. Contagem de variáveis categóricas (Quais as marcas com mais carros?)
print("\n--- Top 10 Marcas com mais carros registados ---")
print(df['make'].value_counts().head(10))

# 6. Verificar por valores nulos (Missing Values)
print("\n--- Valores Nulos (Buracos) por Coluna ---")
print(df.isnull().sum())

# 7. Visualizar a Distribuição do Ano (Histograma)
plt.figure(figsize=(8, 5))
plt.hist(df['year'].dropna(), bins=30, color='skyblue', edgecolor='black')
plt.xlabel('Ano')
plt.ylabel('Frequência (Quantidade de Carros)')
plt.title('Distribuição dos Anos dos Veículos')
plt.show()

# 8. Visualizar a Distribuição da Eficiência (MPG - comb08)
plt.figure(figsize=(8, 5))
plt.hist(df['comb08'].dropna(), bins=30, color='lightgreen', edgecolor='black')
plt.xlabel('Eficiência (Milhas por Galão - comb08)')
plt.ylabel('Frequência')
plt.title('Distribuição da Eficiência de Combustível')
plt.show()