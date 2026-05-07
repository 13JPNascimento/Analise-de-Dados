import pandas as pd
import os

# 1. Definir caminhos
pasta_atual = os.path.dirname(os.path.abspath(__file__))
caminho_v1 = os.path.join(pasta_atual, "vehicles.csv")
caminho_v2 = os.path.join(pasta_atual, "vehicles2.csv")

print("A carregar base de dados original (vehicles.csv)...")
df1 = pd.read_csv(caminho_v1, low_memory=False)

# 2. Carregar a segunda base (vehicles2.csv) com as colunas EXATAS que o Python detetou
# Vamos trazer a marca, modelo, ano, preço e quilometragem
colunas_v2 = ['manufacturer', 'model', 'year', 'price', 'odometer'] 

print("A carregar base de dados pesada (vehicles2.csv)...")
df2 = pd.read_csv(caminho_v2, usecols=colunas_v2, low_memory=False)

# 3. Preparar as chaves para o merge
print("A preparar as colunas para o merge...")
# Renomear 'manufacturer' para 'make' para ser igual à base de dados 1
df2 = df2.rename(columns={'manufacturer': 'make'})

# DICA EXTRA: Como as bases vêm de sítios diferentes, vamos garantir que 
# as marcas e os modelos ficam todos em letras minúsculas para o Pandas não falhar o cruzamento (Ex: 'Toyota' vs 'toyota')
df1['make'] = df1['make'].astype(str).str.lower()
df1['model'] = df1['model'].astype(str).str.lower()
df2['make'] = df2['make'].astype(str).str.lower()
df2['model'] = df2['model'].astype(str).str.lower()

# 4. Realizar o Merge
print("A realizar o merge...")
df_final = pd.merge(df1, df2, on=['make', 'model', 'year'], how='left')

# 5. Ver o resultado
print("\n--- MERGE CONCLUIDO COM SUCESSO! ---")
print(f"O teu ficheiro final tem {df_final.shape[0]} linhas e {df_final.shape[1]} colunas.")
print("\nPrimeiras 5 linhas com a eficiencia (comb08), preco e quilometros:")
print(df_final[['make', 'model', 'year', 'comb08', 'price', 'odometer']].head())