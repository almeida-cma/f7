import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURAÇÕES E DIRETÓRIOS ---
ARQUIVO_ML = Path("relatorios/resultados_simulacao_ml_maio.csv")
ARQUIVO_ORACLE = Path("relatorios/validacao_cientifica_nsga2/resultados_oracle_completo.csv")
OUTPUT_DIR = Path("resultados_otimizacao")
OUTPUT_DIR.mkdir(exist_ok=True)

# Parâmetros do Projeto
HORIZONTE_MAX = 720  # 30 dias em horas

# Configuração Visual Profissional
try:
    sns.set_style("whitegrid")
except:
    plt.style.use('ggplot')

plt.rcParams['figure.figsize'] = (16, 10)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 12

# Cores Semânticas
COR_ML = '#c0392b'      # Vermelho (Realista/Risco)
COR_ORACLE = '#27ae60'  # Verde (Ideal)
COR_AZUL = '#2980b9'    # Azul (Neutro/Seguro)

def carregar_e_unificar_dados():
    """
    Carrega os dados e retorna tanto o Merge quanto as contagens brutas.
    """
    print(">>> [1/4] Carregando bases de dados (ML e Oracle)...")
    
    if not ARQUIVO_ML.exists():
        print(f"ERRO FATAL: Arquivo {ARQUIVO_ML} não encontrado.")
        sys.exit()
    if not ARQUIVO_ORACLE.exists():
        print(f"ERRO FATAL: Arquivo {ARQUIVO_ORACLE} não encontrado.")
        sys.exit()
        
    df_ml = pd.read_csv(ARQUIVO_ML)
    df_orc = pd.read_csv(ARQUIVO_ORACLE)
    
    # Contagens de Vazão (Quantos conseguiram entrar no leito)
    qtd_ml = len(df_ml)
    qtd_orc = len(df_orc)
    
    # Detecção Dinâmica de Leitos
    num_leitos = df_ml['leito_idx'].nunique() if 'leito_idx' in df_ml.columns else 0
    print(f"   > Capacidade Detectada: {num_leitos} Leitos")
    print(f"   > Pacientes Alocados: ML={qtd_ml} | Oracle={qtd_orc}")
    
    # --- CORREÇÃO DE DADOS FALTANTES ---
    if 'chegada' not in df_ml.columns:
        df_ml['chegada'] = df_ml['inicio'] - df_ml['espera_horas']
    
    # Padronização de nomes
    df_orc = df_orc.rename(columns={
        'espera_oracle': 'espera_orc', 
        'inicio': 'inicio_orc', 
        'fim': 'fim_orc', 
        'leito_idx': 'leito_orc'
    })
    
    df_ml = df_ml.rename(columns={
        'espera_horas': 'espera_ml', 
        'inicio': 'inicio_ml', 
        'fim': 'fim_ml', 
        'leito_idx': 'leito_ml'
    })
    
    # Merge (Cruza dados pelo ID do Paciente)
    df_master = pd.merge(
        df_ml[['paciente_id', 'gravidade', 'chegada', 'inicio_ml', 'fim_ml', 'espera_ml', 'los_real_dias', 'los_predito_dias', 'leito_ml']],
        df_orc[['paciente_id', 'inicio_orc', 'fim_orc', 'espera_orc', 'leito_orc']],
        on='paciente_id',
        how='inner',
        suffixes=('_ml', '_orc')
    )
    
    # KPIs de Diferença
    df_master['delta_espera'] = df_master['espera_ml'] - df_master['espera_orc']
    df_master['delta_saida'] = df_master['fim_ml'] - df_master['fim_orc']
    df_master['erro_ia_dias'] = df_master['los_predito_dias'] - df_master['los_real_dias']
    
    # Flags de Estouro de Horizonte
    df_master['estourou_ml'] = df_master['fim_ml'] > HORIZONTE_MAX
    df_master['estourou_orc'] = df_master['fim_orc'] > HORIZONTE_MAX
    
    stats_vazao = {'ml': qtd_ml, 'orc': qtd_orc}
    
    print(f"   - Dados consolidados: {len(df_master)} pacientes pareados.")
    return df_master, num_leitos, stats_vazao

def gerar_relatorio_completo(df, num_leitos, stats_vazao):
    """
    Gera o relatório de texto incluindo a análise de VAZÃO (Throughput).
    """
    print(">>> [2/4] Gerando Dossiê Estratégico (TXT)...")
    caminho_txt = OUTPUT_DIR / "Dossie_Analitico_Completo.txt"
    
    # Cálculos estatísticos
    media_ml = df['espera_ml'].mean()
    media_orc = df['espera_orc'].mean()
    max_ml = df['espera_ml'].max()
    max_orc = df['espera_orc'].max()
    
    pacientes_presos_ml = df['estourou_ml'].sum()
    pacientes_presos_orc = df['estourou_orc'].sum()
    
    horas_excedentes_ml = df[df['estourou_ml']]['fim_ml'].apply(lambda x: x - HORIZONTE_MAX).sum()
    horas_excedentes_orc = df[df['estourou_orc']]['fim_orc'].apply(lambda x: x - HORIZONTE_MAX).sum()

    with open(caminho_txt, 'w', encoding='utf-8') as f:
        f.write(f"RELATÓRIO DE INTELIGÊNCIA: GESTÃO DE LEITOS (CENÁRIO: {num_leitos} LEITOS)\n")
        f.write("====================================================================\n")
        f.write("Comparativo de Eficiência: Inteligência Artificial vs Cenário Ideal (Oracle)\n\n")
        
        # 1. QUADRO GERAL (Agora com VAZÃO)
        f.write("1. QUADRO DE EFICIÊNCIA GERAL\n")
        f.write("   Indicador                     | Mundo ML (Real) | Mundo Oracle (Ideal) | Diferença (Impacto)\n")
        f.write("   ------------------------------|-----------------|----------------------|---------------------\n")
        f.write(f"   Pacientes Atendidos (Vazão)   | {stats_vazao['ml']:15d} | {stats_vazao['orc']:20d} | {stats_vazao['ml'] - stats_vazao['orc']:+19d}\n")
        f.write(f"   Espera Média (h)              | {media_ml:15.2f} | {media_orc:20.2f} | {media_ml - media_orc:+19.2f}\n")
        f.write(f"   Pior Espera Registrada (h)    | {max_ml:15.1f} | {max_orc:20.1f} | {max_ml - max_orc:+19.1f}\n")
        f.write(f"   Pacientes 'Presos' (>30 dias) | {pacientes_presos_ml:15d} | {pacientes_presos_orc:20d} | {pacientes_presos_ml - pacientes_presos_orc:+19d}\n")
        f.write(f"   Dívida de Horas (Estouro)     | {horas_excedentes_ml:15.1f} | {horas_excedentes_orc:20.1f} | {horas_excedentes_ml - horas_excedentes_orc:+19.1f}\n\n")
        
        f.write("   ANÁLISE DE PERDA DE CAPACIDADE:\n")
        diff_vazao = stats_vazao['orc'] - stats_vazao['ml']
        if diff_vazao > 0:
            f.write(f"   O erro de predição do modelo causou a perda de {diff_vazao} atendimentos.\n")
            f.write(f"   Isso significa que leitos ficaram travados indevidamente, impedindo a entrada de novos pacientes.\n\n")
        else:
            f.write(f"   A capacidade de atendimento foi mantida igual em ambos os cenários.\n\n")

        # 2. ANÁLISE DE TRIAGEM
        f.write("2. AUDITORIA DE TRIAGEM (Priorização por Gravidade)\n")
        f.write("   Gravidade | Espera Média ML | Espera Média Oracle | Delta\n")
        f.write("   ----------|-----------------|---------------------|------\n")
        
        for g in sorted(df['gravidade'].unique()):
            avg_ml = df[df['gravidade'] == g]['espera_ml'].mean()
            avg_orc = df[df['gravidade'] == g]['espera_orc'].mean()
            f.write(f"      G{g}     | {avg_ml:10.1f} h    | {avg_orc:14.1f} h    | {avg_ml - avg_orc:+.1f} h\n")
            
        # 3. LISTA DE ESTOUROS
        f.write("\n3. LISTA NEGRA: PACIENTES QUE ESTOURARAM O HORIZONTE (MUNDO ML)\n")
        f.write(f"   {'ID':<8} | {'LEITO':<6} | {'SAÍDA (h)':<10} | {'EXTRA (h)':<10} | {'REAL (d)':<10} | {'PREV (d)':<10} | {'ERRO IA'}\n")
        f.write("   " + "-"*80 + "\n")
        
        estourados = df[df['estourou_ml']].sort_values('fim_ml', ascending=False)
        for _, row in estourados.iterrows():
            extra = row['fim_ml'] - HORIZONTE_MAX
            f.write(f"   {int(row['paciente_id']):<8} | {int(row['leito_ml']):<6} | "
                    f"{int(row['fim_ml']):<10} | +{int(extra):<9} | "
                    f"{row['los_real_dias']:<10.1f} | {row['los_predito_dias']:<10.1f} | {row['erro_ia_dias']:+.1f} d\n")

        # 4. INTERPRETAÇÃO AUTOMÁTICA
        f.write("\n4. INTERPRETAÇÃO ESTRATÉGICA DO RESULTADO:\n")
        f.write("   " + "-"*40 + "\n")
        if (media_ml - media_orc) < 0:
            f.write("   RESULTADO: O Mundo ML foi ligeiramente mais rápido por acaso estatístico.\n")
        elif (media_ml - media_orc) == 0:
            f.write("   RESULTADO: Empate Técnico (Sobra de recursos).\n")
        else:
            f.write("   RESULTADO: O Mundo Oracle venceu.\n")
            f.write(f"   ANÁLISE: O hospital deixou de atender {diff_vazao} pessoas e aumentou a espera média\n")
            f.write("   devido à incerteza na previsão de alta (LOS).\n")

    print(f"   - Relatório salvo em: {caminho_txt}")

def gerar_graficos_finais(df):
    print(">>> [3/4] Gerando painel de gráficos...")
    
    # GRÁFICO 1: Dívida Técnica (Barras)
    horas_ml = df[df['estourou_ml']]['fim_ml'].apply(lambda x: x - HORIZONTE_MAX).sum()
    horas_orc = df[df['estourou_orc']]['fim_orc'].apply(lambda x: x - HORIZONTE_MAX).sum()
    
    plt.figure(figsize=(10, 6))
    plt.bar(['Mundo ML (Realista)', 'Mundo Oracle (Ideal)'], [horas_ml, horas_orc], 
            color=[COR_ML, COR_ORACLE], alpha=0.8, edgecolor='black')
    plt.title('Dívida Operacional: Horas de Ocupação Invadindo o Mês Seguinte', fontsize=16, fontweight='bold')
    plt.ylabel('Total de Horas Excedentes (>720h)')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.savefig(OUTPUT_DIR / "1_Divida_Operacional.png")
    plt.close()
    
    # GRÁFICO 2: Correlação (Scatter)
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=df, x='erro_ia_dias', y='delta_espera', hue='gravidade', palette='viridis', s=100, alpha=0.7)
    plt.axvline(0, color='gray', linestyle='--')
    plt.axhline(0, color='gray', linestyle='--')
    plt.title('Impacto do Erro da IA no Atraso da Fila', fontsize=16, fontweight='bold')
    plt.xlabel('Erro da IA (Dias Previstos - Dias Reais)')
    plt.ylabel('Atraso Adicional Gerado (Horas)')
    plt.legend(title='Gravidade')
    plt.savefig(OUTPUT_DIR / "2_Impacto_Erro_IA.png")
    plt.close()
    
    # GRÁFICO 3: Boxplot Espera
    df_long = pd.melt(df, id_vars=['gravidade'], value_vars=['espera_ml', 'espera_orc'], 
                      var_name='Cenario', value_name='Espera')
    df_long['Cenario'] = df_long['Cenario'].map({'espera_ml': 'ML (Real)', 'espera_orc': 'Oracle (Ideal)'})
    
    plt.figure(figsize=(12, 8))
    sns.boxplot(data=df_long, x='gravidade', y='Espera', hue='Cenario', 
                palette={'ML (Real)': COR_ML, 'Oracle (Ideal)': COR_ORACLE},
                showfliers=False) 
    plt.title('Distribuição da Espera por Gravidade e Cenário', fontsize=16, fontweight='bold')
    plt.xlabel('Nível de Gravidade')
    plt.ylabel('Horas de Espera')
    plt.savefig(OUTPUT_DIR / "3_Distribuicao_Espera.png")
    plt.close()

    # GRÁFICO 4: Histograma de Erros (MATPLOTLIB PURO)
    plt.figure(figsize=(10, 6))
    dados_hist = df['erro_ia_dias'].dropna().to_numpy()
    
    counts, bins, patches = plt.hist(dados_hist, bins=30, edgecolor='black', alpha=0.8)
    
    for count, x, patch in zip(counts, bins, patches):
        if x < 0: patch.set_facecolor(COR_ML)
        else: patch.set_facecolor(COR_AZUL)

    plt.axvline(0, color='black', linestyle='--', linewidth=3, label="Previsão Perfeita")
    plt.title('Distribuição dos Erros de Predição (Viés do Modelo)', fontsize=16, fontweight='bold')
    plt.xlabel('Erro (Dias) -> Vermelho: Subestimou / Azul: Superestimou')
    plt.ylabel('Frequência')
    plt.legend()
    plt.savefig(OUTPUT_DIR / "4_Histograma_Erros.png")
    plt.close()

def main():
    print("=======================================================")
    print("   SCRIPT 10: ANÁLISE DIDÁTICA FINAL (COM VAZÃO)        ")
    print("=======================================================")
    
    # 1. Carregar (agora retorna stats_vazao)
    df_completo, num_leitos, stats_vazao = carregar_e_unificar_dados()
    
    # 2. Relatório (recebe stats_vazao)
    gerar_relatorio_completo(df_completo, num_leitos, stats_vazao)
    
    # 3. Gráficos
    gerar_graficos_finais(df_completo)
    
    print("\n[SUCESSO] Relatórios gerados em 'resultados_otimizacao'.")

if __name__ == "__main__":
    main()