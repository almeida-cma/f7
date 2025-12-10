import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURAÇÕES ---
RELATORIOS_DIR = Path("relatorios")
GRAFICOS_DIR = Path("graficos")
GRAFICOS_DIR.mkdir(exist_ok=True)

# Cores Semafóricas
CORES_GRAVIDADE = {
    1: '#c0392b', # Vermelho (Crítico)
    2: '#e67e22', # Laranja
    3: '#f1c40f', # Amarelo
    4: '#27ae60'  # Verde (Eletivo)
}

def gerar_gantt_ml():
    print("--- GERANDO GRÁFICO DE GANTT (CENÁRIO MUNDO ML / REALISTA) ---")
    
    arquivo_input = RELATORIOS_DIR / "resultados_simulacao_ml_maio.csv"
    
    if not arquivo_input.exists():
        print("ERRO: Arquivo resultados_simulacao_ml_maio.csv não encontrado.")
        return

    df = pd.read_csv(arquivo_input)
    
    if 'leito_idx' not in df.columns:
        print("ERRO CRÍTICO: Coluna 'leito_idx' não encontrada.")
        print("SOLUÇÃO: Você precisa rodar o Script 2 ATUALIZADO novamente.")
        return

    print(f"Dados carregados: {len(df)} alocações.")

    # Configuração do Gráfico
    fig, ax = plt.subplots(figsize=(20, 15))  #LEITOS_ALTERAR
    leitos_unicos = sorted(df['leito_idx'].unique())
    num_leitos = len(leitos_unicos)

    # Desenhar Barras
    for _, row in df.iterrows():
        leito = row['leito_idx']
        inicio = row['inicio']
        fim = row['fim']
        duracao = fim - inicio
        gravidade = row['gravidade']
        pid = int(row['paciente_id'])
        
        cor = CORES_GRAVIDADE.get(gravidade, '#95a5a6')
        
        # Barra
        ax.barh(y=leito, width=duracao, left=inicio, 
                color=cor, edgecolor='black', linewidth=0.5, alpha=0.9, height=0.6)
        
        # ID do Paciente
        if duracao > 24:
            texto_cor = 'white' if gravidade in [1, 4] else 'black'
            ax.text(inicio + duracao/2, leito, f"P{pid}", 
                    ha='center', va='center', color=texto_cor, 
                    fontsize=7, fontweight='bold')

    # Estilo
    ax.set_title(f"Cronograma Realista (Mundo ML) - Baseado em Predição com Incerteza\nCapacidade: {num_leitos} Leitos | Atendimentos: {len(df)}", 
                 fontsize=16, fontweight='bold', color='#2c3e50', pad=20)
    
    ax.set_yticks(leitos_unicos)
    ax.set_yticklabels([f"Leito UTI {i+1}" for i in leitos_unicos], fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    
    ax.set_xlabel("Horizonte de Simulação (Horas)", fontsize=12)
    ax.set_xlim(0, 750)
    
    xticks = range(0, 750, 24)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"D{i//24}" if (i//24)%5==0 else "" for i in xticks], fontsize=9)
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)

    legend_patches = [mpatches.Patch(color=cor, label=f'Gravidade {g}') for g, cor in CORES_GRAVIDADE.items()]
    ax.legend(handles=legend_patches, title="Prioridade Clínica", loc='upper right', frameon=True, shadow=True)

    caminho_saida = GRAFICOS_DIR / "GANTT_CRONOGRAMA_ML_REALISTA.png"
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=300)
    print(f"Gráfico salvo em: {caminho_saida}")

if __name__ == "__main__":
    gerar_gantt_ml()