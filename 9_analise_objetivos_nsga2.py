import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURAÇÕES ---
RELATORIOS_DIR = Path("relatorios")
VALIDACAO_DIR = RELATORIOS_DIR / "validacao_cientifica_nsga2"
GRAFICOS_DIR = Path("graficos")
GRAFICOS_DIR.mkdir(exist_ok=True)

# Parâmetros usados na Simulação (FUNDAMENTAL SEREM IGUAIS)
PESOS_GRAVIDADE = {
    1: 1000, # Crítico (Peso altíssimo)
    2: 100,  # Urgente
    3: 10,   # Prioritário
    4: 1     # Eletivo
}
NUM_LEITOS = 20   #LEITOS_ALTERAR
HORIZONTE_HORAS = 720
CAPACIDADE_TOTAL_HORAS = NUM_LEITOS * HORIZONTE_HORAS

def calcular_score_risco(df, col_espera='espera_horas'):
    """
    Recalcula a Função Objetivo 1 do NSGA-II:
    Soma de (Tempo de Espera * Peso da Gravidade)
    """
    score_total = 0
    detalhes = {}
    
    for g, peso in PESOS_GRAVIDADE.items():
        # Filtra pacientes dessa gravidade
        sub_df = df[df['gravidade'] == g]
        if not sub_df.empty:
            espera_acumulada = sub_df[col_espera].sum()
            score_parcial = espera_acumulada * peso
            score_total += score_parcial
            
            detalhes[g] = {
                'qtd_pacientes': len(sub_df),
                'espera_media': sub_df[col_espera].mean(),
                'score_contribuicao': score_parcial
            }
        else:
            detalhes[g] = {'qtd_pacientes': 0, 'espera_media': 0, 'score_contribuicao': 0}
            
    return score_total, detalhes

def calcular_eficiencia(df):
    """
    Recalcula a Função Objetivo 2: Eficiência de Ocupação.
    """
    horas_ocupadas_reais = (df['fim'] - df['inicio']).sum()
    taxa_ocupacao = (horas_ocupadas_reais / CAPACIDADE_TOTAL_HORAS) * 100
    # Otimizador buscava 95%
    desvio_meta = abs(95 - taxa_ocupacao)
    return taxa_ocupacao, desvio_meta

def gerar_graficos_objetivos(stats_ml, stats_oracle):
    print("Gerando gráficos comparativos dos objetivos...")
    
    # 1. Comparação do Score de Risco Global (Menor é Melhor)
    plt.figure(figsize=(10, 6))
    scores = [stats_ml['score_risco'], stats_oracle['score_risco']]
    labels = ['Mundo ML (Realista)', 'Mundo Oracle (Ideal)']
    colors = ['#2980b9', '#27ae60']
    
    bars = plt.bar(labels, scores, color=colors, edgecolor='black', alpha=0.8)
    plt.bar_label(bars, fmt='{:,.0f}', padding=3)
    plt.title('Função Objetivo 1: Score de Risco Clínico (Menor é Melhor)\n(Espera × Peso da Gravidade)', fontweight='bold')
    plt.ylabel('Score Ponderado (Unidades Arbitrárias)')
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(GRAFICOS_DIR / "comparativo_objetivo_risco.png")
    plt.close()

    # 2. Espera Média Ponderada por Gravidade (Otimização na Prática)
    # Vamos mostrar como o algoritmo sacrificou G4 para salvar G1
    dados_plot = []
    for g in [1, 2, 3, 4]:
        dados_plot.append({
            'Gravidade': f'G{g}',
            'Cenário': 'ML',
            'Espera Média': stats_ml['detalhes'][g]['espera_media']
        })
        dados_plot.append({
            'Gravidade': f'G{g}',
            'Cenário': 'Oracle',
            'Espera Média': stats_oracle['detalhes'][g]['espera_media']
        })
    
    df_plot = pd.DataFrame(dados_plot)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_plot, x='Gravidade', y='Espera Média', hue='Cenário', palette={'ML': '#2980b9', 'Oracle': '#27ae60'})
    plt.title('Comportamento do Otimizador: Espera Média por Nível de Gravidade', fontweight='bold')
    plt.ylabel('Horas de Espera')
    plt.xlabel('Nível de Prioridade (G1 = Crítico)')
    plt.grid(axis='y', alpha=0.3)
    plt.savefig(GRAFICOS_DIR / "comparativo_espera_por_gravidade.png")
    plt.close()

def main():
    print("--- ANÁLISE MATEMÁTICA DOS OBJETIVOS DO NSGA-II ---")
    
    # 1. Carregar Dados
    # Precisamos do arquivo Oracle COMPLETO (com inicio/fim) para calcular ocupação
    path_ml = RELATORIOS_DIR / "resultados_simulacao_ml_maio.csv"
    path_oracle = VALIDACAO_DIR / "resultados_oracle_completo.csv" # Usar o completo gerado pelo script 3
    
    if not path_ml.exists() or not path_oracle.exists():
        print("ERRO: Arquivos de resultado não encontrados.")
        print("Certifique-se de ter rodado os Scripts 2 e 3 (versões atualizadas).")
        return

    df_ml = pd.read_csv(path_ml)
    df_oracle = pd.read_csv(path_oracle)
    
    print(f"Dados carregados. ML: {len(df_ml)} | Oracle: {len(df_oracle)}")

    # 2. Calcular Métricas ML
    score_ml, det_ml = calcular_score_risco(df_ml, col_espera='espera_horas')
    ocup_ml, desvio_ml = calcular_eficiencia(df_ml)
    
    stats_ml = {
        'score_risco': score_ml, 'detalhes': det_ml, 
        'ocupacao': ocup_ml, 'desvio_meta': desvio_ml
    }

    # 3. Calcular Métricas Oracle
    # Nota: No script 3, a coluna de espera pode ter vindo como 'espera_oracle'
    col_espera_oracle = 'espera_oracle' if 'espera_oracle' in df_oracle.columns else 'espera_horas'
    score_or, det_or = calcular_score_risco(df_oracle, col_espera=col_espera_oracle)
    ocup_or, desvio_or = calcular_eficiencia(df_oracle)
    
    stats_oracle = {
        'score_risco': score_or, 'detalhes': det_or, 
        'ocupacao': ocup_or, 'desvio_meta': desvio_or
    }

    # 4. Gerar Relatório Textual Rico
    caminho_relatorio = RELATORIOS_DIR / "analise_matematica_objetivos.txt"
    
    with open(caminho_relatorio, 'w', encoding='utf-8') as f:
        f.write("RELATÓRIO DE PERFORMANCE DOS OBJETIVOS (NSGA-II)\n")
        f.write("==================================================\n\n")
        
        f.write("1. PARÂMETROS DA OTIMIZAÇÃO\n")
        f.write(f"   - Pesos de Gravidade: {PESOS_GRAVIDADE}\n")
        f.write(f"   - Capacidade Total: {CAPACIDADE_TOTAL_HORAS} horas-leito\n")
        f.write(f"   - Meta de Ocupação: 95%\n\n")
        
        f.write("2. OBJETIVO 1: MINIMIZAÇÃO DE RISCO (Score Ponderado)\n")
        f.write(f"   - Score ML (Incerteza): {score_ml:,.0f}\n")
        f.write(f"   - Score Oracle (Ideal): {score_or:,.0f}\n")
        delta_score = ((score_ml - score_or) / score_or) * 100 if score_or > 0 else 0
        f.write(f"   - Degradação por Incerteza: +{delta_score:.1f}%\n\n")
        
        f.write("   DETALHE DA PRIORIZAÇÃO (Espera Média):\n")
        f.write("   Gravidade | Mundo ML | Mundo Oracle | Delta\n")
        f.write("   ----------|----------|--------------|------\n")
        for g in [1, 2, 3, 4]:
            em_ml = det_ml[g]['espera_media']
            em_or = det_or[g]['espera_media']
            f.write(f"      G{g}     |  {em_ml:5.1f}h  |    {em_or:5.1f}h    | {em_ml-em_or:+.1f}h\n")
            
        f.write("\n3. OBJETIVO 2: EFICIÊNCIA OPERACIONAL\n")
        f.write(f"   - Taxa Ocupação ML: {ocup_ml:.1f}%\n")
        f.write(f"   - Taxa Ocupação Oracle: {ocup_or:.1f}%\n")
        f.write(f"   - Proximidade da Meta (95%): ML desviou {desvio_ml:.1f}pp\n")
        
        f.write("\nCONCLUSÃO TÉCNICA:\n")
        if det_ml[1]['espera_media'] < det_ml[4]['espera_media']:
            f.write("O Otimizador SUCESSO na priorização: Pacientes G1 esperaram menos que G4.\n")
        else:
            f.write("ALERTA: A priorização não foi clara (verificar saturação do sistema).\n")
            
    print(f"Relatório detalhado gerado em: {caminho_relatorio}")
    
    # 5. Gerar Gráficos
    gerar_graficos_objetivos(stats_ml, stats_oracle)
    print(f"Gráficos salvos em: {GRAFICOS_DIR}")

if __name__ == "__main__":
    main()