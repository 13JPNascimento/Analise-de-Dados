import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# ============================================================
# CONFIGURAÇÃO DE CAMINHOS
# ============================================================
pasta_atual = os.path.dirname(os.path.abspath(__file__))
caminho_v1  = os.path.join(pasta_atual, "vehicles.csv")
caminho_v2  = os.path.join(pasta_atual, "vehicles2.csv")

# ============================================================
# 1. CARREGAR vehicles.csv  — BASE TÉCNICA (EPA)
# ============================================================
print("=" * 60)
print("MERGE: vehicles.csv  +  vehicles2.csv")
print("=" * 60)

print("\n[1/5] A carregar vehicles.csv...")
df1 = pd.read_csv(caminho_v1, low_memory=False,
                  usecols=['id', 'make', 'model', 'year',
                           'comb08', 'cylinders', 'fuelType', 'VClass'])

df1['cylinders'] = df1['cylinders'].fillna(0)
df1['comb08']    = pd.to_numeric(df1['comb08'],   errors='coerce')
df1['year']      = pd.to_numeric(df1['year'],     errors='coerce')
df1 = df1.dropna(subset=['make', 'year', 'comb08'])
print(f"  -> {df1.shape[0]:,} linhas carregadas")

# ============================================================
# 2. IDENTIFICAR OS VEÍCULOS MAIS ECONÓMICOS
#    (Top 20% por eficiência, excluindo elétricos puros
#     para focar nos que existem no mercado de usados)
# ============================================================
print("\n[2/5] A identificar os veículos mais económicos...")

# Separar elétricos puros dos restantes
df1_eletricos  = df1[df1['fuelType'] == 'Electricity'].copy()
df1_combustao  = df1[df1['fuelType'] != 'Electricity'].copy()

# Threshold: percentil 75 de eficiência (top 25% mais económicos)
threshold = df1['comb08'].quantile(0.75)
df_economicos = df1[df1['comb08'] >= threshold].copy()

print(f"  -> Threshold de eficiência (p75): {threshold:.1f} MPG")
print(f" -> Veículos económicos selecionados: {df_economicos.shape[0]:,}")

# Resumo por tipo de combustível nos económicos
resumo_fuel = (df_economicos.groupby('fuelType')['comb08']
               .agg(['mean','count'])
               .rename(columns={'mean':'Media_MPG','count':'N'})
               .sort_values('Media_MPG', ascending=False))
print("\n  Distribuição por Combustível (veículos económicos):")
print(resumo_fuel.to_string())

# ============================================================
# 3. CARREGAR vehicles2.csv  — BASE DE MERCADO (Craigslist)
# ============================================================
print("\n[3/5] A carregar vehicles2.csv...")

if not os.path.exists(caminho_v2):
    print("    vehicles2.csv não encontrado!")
    print(" -> A guardar apenas os dados económicos do vehicles.csv")

    caminho_saida = os.path.join(pasta_atual, "base_veiculos_clean.csv")
    df_economicos.to_csv(caminho_saida, index=False)
    print(f"\n  Guardado: base_veiculos_clean.csv ({df_economicos.shape[0]:,} linhas)")
    sys.exit(0)

colunas_v2 = ['manufacturer', 'model', 'year', 'price',
              'odometer', 'paint_color', 'region',
              'condition', 'cylinders', 'fuel', 'transmission', 'state']

# Ler apenas colunas que existirem (segurança)
df2_sample  = pd.read_csv(caminho_v2, nrows=1, low_memory=False)
colunas_ler = [c for c in colunas_v2 if c in df2_sample.columns]

df2 = pd.read_csv(caminho_v2, usecols=colunas_ler, low_memory=False)
df2 = df2.rename(columns={'manufacturer': 'make', 'fuel': 'fuelType_mercado'})
print(f"  -> {df2.shape[0]:,} linhas carregadas")
print(f"  -> Colunas disponíveis: {list(df2.columns)}")

# ============================================================
# 4. LIMPEZA DO vehicles2 ANTES DO MERGE
# ============================================================
print("\n[4/5] A limpar e normalizar vehicles2...")

# Normalizar make e model para lowercase (chave do join)
df2['make']  = df2['make'].astype(str).str.lower().str.strip()
df2['model'] = df2['model'].astype(str).str.lower().str.strip()
df2['year']  = pd.to_numeric(df2['year'], errors='coerce')

# Limpar price e odometer — remover zeros e valores absurdos
df2['price']    = pd.to_numeric(df2['price'],    errors='coerce')
df2['odometer'] = pd.to_numeric(df2['odometer'], errors='coerce')
df2 = df2[(df2['price']    > 500)   | df2['price'].isna()]
df2 = df2[(df2['odometer'] > 100)   | df2['odometer'].isna()]
df2 = df2[(df2['price']    < 500000) | df2['price'].isna()]
df2 = df2.dropna(subset=['make', 'year'])
print(f"  -> Após limpeza: {df2.shape[0]:,} linhas")

# Normalizar o mesmo nos económicos para o join
df_eco_join = df_economicos.copy()
df_eco_join['make_key']  = df_eco_join['make'].str.lower().str.strip()
df_eco_join['model_key'] = df_eco_join['model'].str.lower().str.strip()

df2['make_key']  = df2['make']
df2['model_key'] = df2['model']

# ============================================================
# 5. MERGE — cruzar veículos económicos com dados de mercado
#    Chave: make + year  (model é muito inconsistente entre bases)
# ============================================================
print("\n[5/5] A executar o merge...")

df_merged = pd.merge(
    df_eco_join,
    df2.drop(columns=['make', 'model'], errors='ignore'),
    on=['make_key', 'year'],
    how='inner'   # só o que existe nas duas bases
)

# Remover colunas auxiliares do join
df_merged = df_merged.drop(columns=['make_key', 'model_key'], errors='ignore')

print(f"  -> Linhas após merge: {df_merged.shape[0]:,}")
print(f"  -> Colunas no resultado: {list(df_merged.columns)}")

if df_merged.empty:
    print("\n  Merge resultou em 0 linhas.")
    print("  Possíveis causas:")
    print("  - Os nomes de marca em vehicles2.csv não coincidem com vehicles.csv")
    print("  - Tenta abrir o ficheiro e verificar os valores da coluna 'manufacturer'")
    sys.exit(1)

# ============================================================
# 6. CONSTRUIR BASE FINAL LIMPA
# ============================================================
print("\n--- A construir base final ---")

# Colunas finais desejadas (em português)
col_map = {
    'id':           'ID_EPA',
    'make':         'Marca',
    'model':        'Modelo',
    'year':         'Ano',
    'fuelType':     'Tipo_Combustivel',
    'cylinders':    'Cilindros_EPA',
    'comb08':       'MPG_Eficiencia',
    'VClass':       'Classe_Veiculo',
    'region':       'Regiao',
    'state':        'Estado',
    'price':        'Preco_USD',
    'odometer':     'Odometro_Km',
    'paint_color':  'Cor',
    'condition':    'Condicao',
    'transmission': 'Transmissao',
    'fuelType_mercado': 'Combustivel_Anuncio',
}

colunas_presentes = {k: v for k, v in col_map.items() if k in df_merged.columns}
df_clean = df_merged[list(colunas_presentes.keys())].copy()
df_clean = df_clean.rename(columns=colunas_presentes)

# Remover duplicados (mesmo carro com múltiplos anúncios — manter o mais barato)
df_clean = df_clean.sort_values('Preco_USD', ascending=True)
df_clean = df_clean.drop_duplicates(subset=['ID_EPA', 'Preco_USD'], keep='first')

print(f"  -> Base final: {df_clean.shape[0]:,} linhas")

# ============================================================
# 7. ESTATÍSTICAS E VISUALIZAÇÕES
# ============================================================
print("\n" + "=" * 60)
print("ANÁLISE: Veículos Económicos com Dados de Mercado")
print("=" * 60)

# 7.1 Sumário geral
print(f"\nTotal de registos combinados: {df_clean.shape[0]:,}")
if 'Preco_USD' in df_clean.columns:
    print(f"Preço médio de mercado: ${df_clean['Preco_USD'].mean():,.0f}")
    print(f"Preço mediano:          ${df_clean['Preco_USD'].median():,.0f}")
if 'Odometro_Km' in df_clean.columns:
    print(f"Odómetro médio:         {df_clean['Odometro_Km'].mean():,.0f} km")
print(f"Eficiência média (MPG): {df_clean['MPG_Eficiencia'].mean():.1f}")

# 7.2 Top marcas nos económicos com mais anúncios
print("\nTop 10 Marcas nos veículos económicos (nº de anúncios):")
print(df_clean['Marca'].value_counts().head(10).to_string())

# 7.3 MPG médio por tipo de combustível
print("\nMPG médio por Tipo de Combustível:")
print(df_clean.groupby('Tipo_Combustivel')['MPG_Eficiencia']
      .agg(['mean','count'])
      .rename(columns={'mean':'Media_MPG','count':'N_Anuncios'})
      .sort_values('Media_MPG', ascending=False)
      .to_string())

sns.set_theme(style="whitegrid")

# GRÁFICO 1 — Boxplot: MPG por Tipo de Combustível
plt.figure(figsize=(11, 6))
order_fuel = (df_clean.groupby('Tipo_Combustivel')['MPG_Eficiencia']
              .median().sort_values(ascending=False).index)
sns.boxplot(data=df_clean, x='Tipo_Combustivel', y='MPG_Eficiencia',
            order=order_fuel, palette='Set2')
plt.xticks(rotation=35, ha='right')
plt.xlabel("Tipo de Combustível")
plt.ylabel("Eficiência (MPG)")
plt.title("MPG por Tipo de Combustível — Veículos Económicos com Anúncios de Mercado")
plt.tight_layout()
plt.savefig(os.path.join(pasta_atual, "grafico1_mpg_combustivel.png"), dpi=150)
plt.show()

# GRÁFICO 2 — Scatter: MPG vs Preço de Mercado
if 'Preco_USD' in df_clean.columns:
    df_plot = df_clean.dropna(subset=['Preco_USD', 'MPG_Eficiencia'])
    df_plot = df_plot[df_clean['Preco_USD'] < df_clean['Preco_USD'].quantile(0.97)]

    plt.figure(figsize=(10, 6))
    top_fuels_plot = df_plot['Tipo_Combustivel'].value_counts().index[:5]
    df_plot_f = df_plot[df_plot['Tipo_Combustivel'].isin(top_fuels_plot)]
    sns.scatterplot(data=df_plot_f, x='MPG_Eficiencia', y='Preco_USD',
                    hue='Tipo_Combustivel', alpha=0.5, palette='deep')
    plt.xlabel("Eficiência (MPG)")
    plt.ylabel("Preço de Mercado (USD)")
    plt.title("Relação entre Eficiência e Preço de Mercado")
    plt.legend(title="Combustível", bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_atual, "grafico2_mpg_vs_preco.png"), dpi=150)
    plt.show()

# GRÁFICO 3 — Boxplot: Odómetro por Nº de Cilindros
if 'Odometro_Km' in df_clean.columns:
    df_cil = df_clean.dropna(subset=['Odometro_Km', 'Cilindros_EPA'])
    df_cil = df_cil[df_cil['Odometro_Km'] < df_cil['Odometro_Km'].quantile(0.95)]
    df_cil['Cilindros_EPA'] = df_cil['Cilindros_EPA'].astype(int).astype(str)

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df_cil, x='Cilindros_EPA', y='Odometro_Km',
                palette='Blues', order=sorted(df_cil['Cilindros_EPA'].unique()))
    plt.xlabel("Número de Cilindros")
    plt.ylabel("Odómetro (km)")
    plt.title("Quilometragem de Mercado por Número de Cilindros")
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_atual, "grafico3_odometro_cilindros.png"), dpi=150)
    plt.show()

# GRÁFICO 4 — Barplot: Cor mais comum nos veículos económicos
if 'Cor' in df_clean.columns:
    cores = df_clean['Cor'].value_counts().dropna().head(10)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=cores.values, y=cores.index, palette='muted')
    plt.xlabel("Número de Anúncios")
    plt.ylabel("Cor")
    plt.title("Cores Mais Comuns nos Veículos Económicos (Mercado)")
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_atual, "grafico4_cores.png"), dpi=150)
    plt.show()

# GRÁFICO 5 — Barplot: Regiões com mais veículos económicos disponíveis
if 'Regiao' in df_clean.columns:
    top_regioes = df_clean['Regiao'].value_counts().head(15)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_regioes.values, y=top_regioes.index, palette='viridis')
    plt.xlabel("Número de Anúncios")
    plt.ylabel("Região")
    plt.title("Top 15 Regiões com Mais Anúncios de Veículos Económicos")
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_atual, "grafico5_regioes.png"), dpi=150)
    plt.show()

# ============================================================
# 8. GUARDAR RESULTADOS
# ============================================================
caminho_clean = os.path.join(pasta_atual, "base_veiculos_clean.csv")
df_clean.to_csv(caminho_clean, index=False)

print(f"\n  base_veiculos_clean.csv guardado! ({df_clean.shape[0]:,} linhas)")
print("  Gráficos guardados na mesma pasta (.png)")
print("\nPrimeiras 5 linhas do resultado:")
print(df_clean.head().to_string(index=False))