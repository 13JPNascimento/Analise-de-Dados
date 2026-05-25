import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# ============================================================
# CONFIGURAÇÃO
# ============================================================
sns.set_theme(style="whitegrid")
pasta_atual = os.path.dirname(os.path.abspath(__file__))
caminho_ficheiro = os.path.join(pasta_atual, "vehicles_integrated.csv")

# ============================================================
# VERIFICAÇÃO — o ficheiro tem de existir
# ============================================================
if not os.path.exists(caminho_ficheiro):
    print(" [ERRO]: 'vehicles_integrated.csv' não encontrado!")
    print("   -> Executa primeiro: python Data_Integration_Eda.py")
    sys.exit(1)

print("A carregar vehicles_integrated.csv...")
df = pd.read_csv(caminho_ficheiro, low_memory=False)
print(f"  -> {df.shape[0]} linhas, {df.shape[1]} colunas")

# Verificar colunas mínimas necessárias
colunas_necessarias = ['comb08', 'fuelType', 'VClass', 'year', 'make']
colunas_em_falta = [c for c in colunas_necessarias if c not in df.columns]
if colunas_em_falta:
    print(f" [ERRO]: Colunas em falta no ficheiro: {colunas_em_falta}")
    sys.exit(1)

# Limpeza de segurança
df = df.dropna(subset=['comb08', 'year', 'make'])
df['comb08'] = pd.to_numeric(df['comb08'], errors='coerce')
df['year'] = pd.to_numeric(df['year'], errors='coerce')
df = df.dropna(subset=['comb08', 'year'])

# Filtrar as 10 marcas mais comuns
top_makes = df['make'].value_counts().index[:10]
df_top = df[df['make'].isin(top_makes)].copy()

# Top 5 classes de veículos
top_classes = df['VClass'].value_counts().index[:5]
df_classes = df[df['VClass'].isin(top_classes)].copy()

# Top 5 tipos de combustível
top_fuels = df['fuelType'].value_counts().index[:5]
df_fuels = df[df['fuelType'].isin(top_fuels)].copy()

print("--- Iniciando Visualizações ---\n")

# ============================================================
# A. GRÁFICOS UNIVARIADOS
# ============================================================

# A.1 — Histograma com KDE (variável numérica: comb08)
print("VISUALIZAÇÃO 1: Distribuição da Eficiência de Combustível (MPG)")
print("  Tipo: Histograma + KDE — variável numérica contínua")
print("  Observações: Distribuição assimétrica à direita; maioria entre 15–25 MPG.")
print("  Anomalias: Cauda longa indica veículos altamente eficientes (híbridos/elétricos).\n")

plt.figure(figsize=(8, 5))
sns.histplot(df["comb08"], bins=30, kde=True, color='steelblue')
plt.xlabel("Milhas por Galão (MPG)")
plt.ylabel("Frequência")
plt.title("Distribuição da Eficiência de Combustível (Univariado — Numérico)")
plt.tight_layout()
plt.show()

# A.2 — Countplot (variável categórica: fuelType)
print("VISUALIZAÇÃO 2: Frequência por Tipo de Combustível")
print("  Tipo: Countplot — variável categórica nominal")
print("  Observações: 'Regular' domina claramente o dataset.")
print("  Anomalias: Dominância de um combustível pode enviesar médias globais de MPG.\n")

plt.figure(figsize=(9, 5))
order_fuel = df['fuelType'].value_counts().index[:8]
sns.countplot(data=df[df['fuelType'].isin(order_fuel)], x="fuelType",
              order=order_fuel, palette="Set2")
plt.xlabel("Tipo de Combustível")
plt.ylabel("Contagem de Veículos")
plt.title("Frequência por Tipo de Combustível (Univariado — Categórico)")
plt.xticks(rotation=30, ha='right')
plt.tight_layout()
plt.show()

# ============================================================
# B. GRÁFICOS BIVARIADOS
# ============================================================

# B.1 — Boxplot: Classe vs MPG (categórica × numérica)
print("VISUALIZAÇÃO 3: MPG por Classe de Veículo")
print("  Tipo: Boxplot — categórica (VClass) × numérica (comb08)")
print("  Observações: Carros compactos têm mediana superior a SUVs e pickup trucks.")
print("  Anomalias: Outliers no topo dos compactos representam tecnologias muito eficientes.\n")

plt.figure(figsize=(11, 6))
sns.boxplot(data=df_classes, x="VClass", y="comb08", palette="pastel")
plt.xlabel("Classe do Veículo")
plt.ylabel("Milhas por Galão (MPG)")
plt.title("Distribuição de MPG por Classe de Veículo (Bivariado: Cat × Num)")
plt.xticks(rotation=20, ha='right')
plt.tight_layout()
plt.show()

# B.2 — Regplot: Ano vs MPG (numérica × numérica)
print("VISUALIZAÇÃO 4: Evolução da Eficiência ao Longo dos Anos")
print("  Tipo: Regressão linear — numérica (year) × numérica (comb08)")
print("  Observações: Tendência crescente clara de eficiência ao longo do tempo.")
print("  Anomalias: Linha ascendente confirma impacto das regulações ambientais.\n")

amostra = df.sample(min(2000, len(df)), random_state=42)
plt.figure(figsize=(10, 6))
sns.regplot(data=amostra, x="year", y="comb08",
            scatter_kws={'alpha': 0.2, 'color': 'gray'},
            line_kws={'color': 'red', 'linewidth': 2})
plt.xlabel("Ano do Veículo")
plt.ylabel("Milhas por Galão (MPG)")
plt.title("Relação entre Ano e Eficiência de Combustível (Bivariado: Num × Num)")
plt.tight_layout()
plt.show()

# ============================================================
# C. GRÁFICOS MULTIVARIADOS / FACETADOS
# ============================================================

# C.1 — Scatterplot com Hue (ano × MPG, colorido por combustível)
print("VISUALIZAÇÃO 5: Eficiência por Ano codificado por Tipo de Combustível")
print("  Tipo: Scatterplot multivariado com hue — 3 variáveis simultâneas")
print("  Observações: Tipos alternativos surgem e destacam-se em anos mais recentes.")
print("  Anomalias: Pontos no topo (MPG alto) pertencem a combustíveis específicos.\n")

amostra_fuels = df_fuels.sample(min(2000, len(df_fuels)), random_state=42)
plt.figure(figsize=(10, 6))
sns.scatterplot(data=amostra_fuels, x="year", y="comb08",
                hue="fuelType", palette="deep", alpha=0.6)
plt.xlabel("Ano do Veículo")
plt.ylabel("Milhas por Galão (MPG)")
plt.title("Eficiência por Ano × Tipo de Combustível (Multivariado com Hue)")
plt.legend(title="Combustível", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# C.2 — Catplot facetado: Marca × MPG por Classe
print("VISUALIZAÇÃO 6: MPG por Marca, facetado por Classe de Veículo")
print("  Tipo: Catplot (boxplot facetado) — 3 variáveis: make, comb08, VClass")
print("  Observações: Honda e Toyota mantêm médias altas em compactos.")
print("  Anomalias: Espaços vazios indicam que certas marcas não fabricam nessa classe.\n")

g = sns.catplot(
    data=df_top[df_top['VClass'].isin(top_classes)],
    x="make",
    y="comb08",
    col="VClass",
    col_wrap=3,
    kind="box",
    palette="muted",
    height=4,
    aspect=1.2,
    showfliers=False
)
g.set_axis_labels("Marca", "MPG")
g.set_titles("Classe: {col_name}")
g.figure.subplots_adjust(top=0.88)
g.figure.suptitle("Eficiência por Marca — Facetado por Classe (Multivariado Facetado)",
                   fontsize=13, fontweight='bold')
for ax in g.axes.flat:
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha('right')
plt.tight_layout()
plt.show()

# ============================================================
# BÓNUS — Heatmap de Correlação (se houver colunas numéricas)
# ============================================================
colunas_num = df.select_dtypes(include='number').columns.tolist()
colunas_num_relevantes = [c for c in ['comb08', 'year', 'cylinders', 'price', 'odometer']
                          if c in colunas_num]

if len(colunas_num_relevantes) >= 3:
    print("VISUALIZAÇÃO BÓNUS: Heatmap de Correlação entre Variáveis Numéricas")
    corr = df[colunas_num_relevantes].corr()

    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, square=True, linewidths=0.5)
    plt.title("Heatmap de Correlação — Variáveis Numéricas")
    plt.tight_layout()
    plt.show()

print("\n Todas as visualizações concluídas com sucesso!")