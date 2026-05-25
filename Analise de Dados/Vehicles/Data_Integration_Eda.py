import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ============================================================
# CONFIGURAÇÃO DE CAMINHOS
# ============================================================
pasta_atual = os.path.dirname(os.path.abspath(__file__))
caminho_v1 = os.path.join(pasta_atual, "vehicles.csv")

# ============================================================
# 1. CARREGAMENTO E LIMPEZA INICIAL
# ============================================================
print("A carregar vehicles.csv...")
df = pd.read_csv(caminho_v1, low_memory=False)

# Colunas relevantes para análise
cols = ['id', 'make', 'model', 'year', 'comb08', 'cylinders', 'VClass', 'fuelType']
df = df[cols].copy()

print(f"Dataset original: {df.shape[0]} linhas, {df.shape[1]} colunas")

# Remover nulos nas colunas críticas
df = df.dropna(subset=['comb08', 'make', 'year'])

# Preencher cilindros nulos com 0 (ex: elétricos)
df['cylinders'] = df['cylinders'].fillna(0)

# Garantir tipos corretos
df['year'] = df['year'].astype(int)
df['comb08'] = pd.to_numeric(df['comb08'], errors='coerce')
df = df.dropna(subset=['comb08'])

print(f"Após limpeza básica: {df.shape[0]} linhas")

# ============================================================
# 2. INTEGRAÇÃO DE DADOS (merge com segunda fonte)
# ============================================================
# Verifica se existe vehicles2.csv para enriquecer os dados
caminho_v2 = os.path.join(pasta_atual, "vehicles2.csv")

if os.path.exists(caminho_v2):
    print("vehicles2.csv encontrado — a integrar dados de mercado...")

    try:
        # Tentar detetar as colunas disponíveis
        df2_sample = pd.read_csv(caminho_v2, nrows=5, low_memory=False)
        print(f"Colunas em vehicles2.csv: {list(df2_sample.columns)}")

        colunas_mercado = ['manufacturer', 'model', 'year', 'price', 'odometer', 'paint_color']
        colunas_existentes = [c for c in colunas_mercado if c in df2_sample.columns]

        if not colunas_existentes:
            raise ValueError("Nenhuma coluna de mercado reconhecida em vehicles2.csv.")

        df2 = pd.read_csv(caminho_v2, usecols=colunas_existentes, low_memory=False)

        # Renomear manufacturer → make se existir
        if 'manufacturer' in df2.columns:
            df2 = df2.rename(columns={'manufacturer': 'make'})

        # Normalizar texto para o merge
        for col_text in ['make', 'model']:
            if col_text in df2.columns:
                df2[col_text] = df2[col_text].astype(str).str.lower().str.strip()
        if 'year' in df2.columns:
            df2['year'] = pd.to_numeric(df2['year'], errors='coerce')

        df['make_lower'] = df['make'].str.lower().str.strip()
        df['model_lower'] = df['model'].str.lower().str.strip()

        chaves = ['year']
        if 'make' in df2.columns:
            chaves.insert(0, 'make')
            df2 = df2.rename(columns={'make': 'make_lower'})
            df['make_lower'] = df['make'].str.lower().str.strip()
        if 'model' in df2.columns:
            chaves.insert(1, 'model')
            df2 = df2.rename(columns={'model': 'model_lower'})

        df_integrado = pd.merge(
            df, df2,
            left_on=[c + '_lower' if c in ['make', 'model'] else c for c in chaves],
            right_on=chaves,
            how='left'
        )

        df_integrado = df_integrado.drop(columns=[c for c in ['make_lower', 'model_lower'] if c in df_integrado.columns])
        print(f"Merge concluído: {df_integrado.shape[0]} linhas, {df_integrado.shape[1]} colunas")

    except Exception as e:
        print(f"Aviso: Não foi possível integrar vehicles2.csv ({e}). A continuar apenas com vehicles.csv.")
        df_integrado = df.copy()

else:
    print("vehicles2.csv não encontrado — a usar apenas vehicles.csv.")
    df_integrado = df.copy()

# ============================================================
# 3. ESTATÍSTICAS DESCRITIVAS
# ============================================================
print("\n--- Resumo Estatístico (comb08 - MPG) ---")
print(df_integrado['comb08'].describe())

# Top 10 marcas com mais registos
top_makes = df_integrado['make'].value_counts().index[:10]
df_top = df_integrado[df_integrado['make'].isin(top_makes)].copy()

make_summary = df_top.groupby("make").agg(
    Media_MPG=("comb08", "mean"),
    Max_MPG=("comb08", "max"),
    N_Veiculos=("id", "count")
).reset_index().sort_values(by="Media_MPG", ascending=False)

print("\n--- Resumo por Marca (Top 10) ---")
print(make_summary.to_string(index=False))

# ============================================================
# 4. EDA — VISUALIZAÇÕES
# ============================================================
sns.set_theme(style="whitegrid")

# 4.1 Histograma da eficiência
plt.figure(figsize=(8, 5))
plt.hist(df_integrado["comb08"], bins=30, color='skyblue', edgecolor="black")
plt.xlabel("Milhas por Galão (MPG)")
plt.ylabel("Frequência")
plt.title("Distribuição da Eficiência de Combustível")
plt.tight_layout()
plt.show()

# 4.2 Média de MPG por Marca
plt.figure(figsize=(10, 6))
sns.barplot(data=make_summary, x="make", y="Media_MPG", palette="viridis")
plt.xticks(rotation=45, ha='right')
plt.xlabel("Marca")
plt.ylabel("Média MPG")
plt.title("Média de Eficiência (MPG) por Marca — Top 10")
plt.tight_layout()
plt.show()

# 4.3 Boxplot por Classe de Veículo
common_classes = df_top['VClass'].value_counts().index[:5]
df_classes = df_top[df_top['VClass'].isin(common_classes)]

plt.figure(figsize=(12, 6))
sns.boxplot(data=df_classes, x="VClass", y="comb08", palette="pastel")
plt.xticks(rotation=30, ha='right')
plt.xlabel("Classe do Veículo")
plt.ylabel("MPG")
plt.title("Distribuição de MPG por Classe de Veículo")
plt.tight_layout()
plt.show()

# ============================================================
# 5. GUARDAR FICHEIRO INTEGRADO PARA Data_Visualization.py
# ============================================================
caminho_saida = os.path.join(pasta_atual, "vehicles_integrated.csv")
df_integrado.to_csv(caminho_saida, index=False)
print(f"\n Ficheiro guardado: vehicles_integrated.csv ({df_integrado.shape[0]} linhas)")
print("   -> Podes agora executar Data_Visualization.py")