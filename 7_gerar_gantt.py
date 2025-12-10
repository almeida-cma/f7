import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURAÇÕES ---
RELATORIOS_DIR = Path("relatorios")
VALIDACAO_DIR = RELATORIOS_DIR / "validacao_cientifica_nsga2"
GRAFICOS_DIR = Path("graficos")
GRAFICOS_DIR.mkdir(exist_ok=True)

# Cores Semafóricas para Gravidade
# G1 (Vermelho) = Crítico / G4 (Verde) = Eletivo
CORES_GRAVIDADE = {
    1: '#c0392b', # Vermelho Escuro
    2: '#e67e22', # Laranja
    3: '#f1c40f', # Amarelo
    4: '#27ae60'  # Verde
}

def gerar_gantt_detalhado():
    print("--- GERANDO GRÁFICO DE GANTT (CRONOGRAMA ORACLE) ---")
    
    # 1. Carregar Dados Detalhados
    arquivo_input = VALIDACAO_DIR / "resultados_oracle_completo.csv"
    
    if not arquivo_input.exists():
        print(f"ERRO: Arquivo {arquivo_input} não encontrado.")
        print("DICA: Execute o script '3_validacao_nsga2_oracle.py' novamente.")
        return

    df = pd.read_csv(arquivo_input)
    print(f"Dados carregados: {len(df)} alocações.")

    # 2. Configurar o Gráfico Panorâmico
    # Largura 20 (bem largo) para caber o mês inteiro
    fig, ax = plt.subplots(figsize=(20, 15))  #LEITOS_ALTERAR
    
    # Identificar quantos leitos foram usados (deve ser 5)
    leitos_unicos = sorted(df['leito_idx'].unique())
    num_leitos = len(leitos_unicos)

    # 3. Desenhar as Barras (Pacientes)
    for _, row in df.iterrows():
        leito = row['leito_idx']
        inicio = row['inicio']
        fim = row['fim']
        duracao = fim - inicio
        gravidade = row['gravidade']
        pid = int(row['paciente_id'])
        
        cor = CORES_GRAVIDADE.get(gravidade, '#95a5a6') # Cinza se não mapeado
        
        # Barra Horizontal
        # left = onde começa no tempo
        # width = duração da internação
        ax.barh(y=leito, width=duracao, left=inicio, 
                color=cor, edgecolor='black', linewidth=0.5, alpha=0.9, height=0.6)
        
        # Rotular o ID do Paciente (apenas se a barra for grande o suficiente)
        if duracao > 24: # Só escreve se ficar mais de 24h, senão polui
            texto_cor = 'white' if gravidade in [1, 4] else 'black'
            ax.text(inicio + duracao/2, leito, f"P{pid}", 
                    ha='center', va='center', color=texto_cor, 
                    fontsize=7, fontweight='bold')

    # 4. Estilização Profissional
    ax.set_title(f"Cronograma de Ocupação Otimizada (Cenário Oracle)\nCapacidade: {num_leitos} Leitos | Demanda: {len(df)} Pacientes", 
                 fontsize=16, fontweight='bold', color='#2c3e50', pad=20)
    
    # Eixo Y (Leitos)
    ax.set_yticks(leitos_unicos)
    ax.set_yticklabels([f"Leito UTI {i+1}" for i in leitos_unicos], fontsize=12, fontweight='bold')
    ax.invert_yaxis() # Leito 1 no topo
    
    # Eixo X (Tempo)
    ax.set_xlabel("Horizonte de Simulação (Horas)", fontsize=12)
    ax.set_xlim(0, 750) # Um pouco mais que 720h (30 dias) para margem
    
    # Grid Vertical para facilitar leitura dos dias
    # Marcar a cada 24h (1 dia)
    xticks = range(0, 750, 24)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"D{i//24}" if (i//24)%5==0 else "" for i in xticks], fontsize=9) # Rótulo a cada 5 dias
    ax.grid(True, axis='x', linestyle='--', alpha=0.3)

    # 5. Legenda de Gravidade
    legend_patches = [mpatches.Patch(color=cor, label=f'Gravidade {g}') for g, cor in CORES_GRAVIDADE.items()]
    ax.legend(handles=legend_patches, title="Prioridade Clínica", loc='upper right', frameon=True, shadow=True)

    # 6. Salvar
    caminho_saida = GRAFICOS_DIR / "GANTT_CRONOGRAMA_FINAL.png"
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=300)
    print(f"Gráfico de Gantt salvo com sucesso em: {caminho_saida}")

if __name__ == "__main__":
    gerar_gantt_detalhado()