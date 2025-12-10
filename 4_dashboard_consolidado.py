import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import logging
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURAÇÕES ---
RELATORIOS_DIR = Path("relatorios")
VALIDACAO_DIR = RELATORIOS_DIR / "validacao_cientifica_nsga2"
DASHBOARD_DIR = Path("dashboard")
DASHBOARD_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# --- CONFIGURAÇÃO VISUAL ---
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (20, 14)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

def carregar_dados():
    try:
        df_ml = pd.read_csv(RELATORIOS_DIR / "resultados_simulacao_ml_maio.csv")
    except:
        df_ml = pd.DataFrame()
        logger.error("Erro ao carregar resultados ML.")
        
    try:
        df_oracle = pd.read_csv(VALIDACAO_DIR / "resultados_oracle.csv")
    except:
        df_oracle = pd.DataFrame()
        logger.error("Erro ao carregar resultados Oracle.")
        
    return df_ml, df_oracle

def gerar_dashboard(df_ml, df_oracle):
    if df_ml.empty: 
        logger.error("DataFrame ML vazio. Abortando.")
        return

    # CORREÇÃO DE TIPAGEM (Evita warnings do Matplotlib)
    cols_num = ['espera_horas', 'gravidade', 'inicio', 'fim', 'los_real_dias', 'los_predito_dias']
    for col in cols_num:
        if col in df_ml.columns:
            df_ml[col] = pd.to_numeric(df_ml[col], errors='coerce')

    fig = plt.figure(constrained_layout=True)
    gs = fig.add_gridspec(3, 4) # Grid 3 linhas x 4 colunas
    
    fig.suptitle('DASHBOARD DE GESTÃO INTELIGENTE DE LEITOS (AI + OTIMIZAÇÃO)', 
                 fontsize=24, fontweight='bold', color='#2c3e50', y=1.02)

    # ==========================================
    # 1. KPIs de Impacto (Topo Esquerda)
    # ==========================================
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.axis('off')
    
    espera_media = df_ml['espera_horas'].mean()
    total_atendimentos = len(df_ml)
    # Taxa de Ocupação Real (Cenário de Estresse 30 leitos)
    horas_totais_leitos = 20 * 720 #LEITOS_ALTERAR
    horas_ocupadas = (df_ml['fim'] - df_ml['inicio']).sum()
    ocupacao = min(100, (horas_ocupadas / horas_totais_leitos) * 100)
    
    ax1.text(0.0, 0.9, "CENÁRIO DE ESTRESSE", fontsize=12, color='gray', fontweight='bold')
    ax1.text(0.0, 0.75, f"{total_atendimentos}", fontsize=36, color='#2980b9', fontweight='bold')
    ax1.text(0.0, 0.65, "Pacientes Triados", fontsize=12)
    
    ax1.text(0.0, 0.45, f"{ocupacao:.1f}%", fontsize=36, color='#c0392b', fontweight='bold')
    ax1.text(0.0, 0.35, "Taxa de Ocupação", fontsize=12)
    
    ax1.text(0.0, 0.15, f"{espera_media:.1f} h", fontsize=36, color='#e67e22', fontweight='bold')
    ax1.text(0.0, 0.05, "Tempo Médio de Espera", fontsize=12)

    # ==========================================
    # 2. Curva de Ocupação (Topo Centro-Direita)
    # ==========================================
    ax2 = fig.add_subplot(gs[0, 1:4])
    timeline = np.zeros(721)
    for _, r in df_ml.iterrows():
        ini, fim = int(r['inicio']), int(r['fim'])
        ini, fim = max(0, ini), min(720, fim)
        if fim > ini: timeline[ini:fim] += 1
    
    ax2.plot(timeline, color='#34495e', lw=2, label='Ocupação Real')
    ax2.axhline(20, color='#e74c3c', linestyle='--', linewidth=2, label='Capacidade Máxima (20 Leitos)') #LEITOS_ALTERAR
    ax2.fill_between(range(721), timeline, alpha=0.2, color='#34495e')
    
    ax2.set_title("Curva de Superlotação Hospitalar (30 Dias)", fontsize=16, fontweight='bold')
    ax2.set_ylabel("Pacientes Internados")
    ax2.set_xlabel("Horas do Mês")
    ax2.legend(loc='upper right')
    ax2.set_ylim(0, 35) # Margem visual   #LEITOS_ALTERAR

    # ==========================================
    # 3. Espera por Gravidade (Meio Esquerda)
    # ==========================================
    ax3 = fig.add_subplot(gs[1, 0:2])
    
    # Agrupar e calcular média
    avg_wait = df_ml.groupby('gravidade')['espera_horas'].mean().reset_index()
    
    sns.barplot(data=avg_wait, x='gravidade', y='espera_horas', palette='viridis', ax=ax3)
    ax3.set_title("Eficiência da Priorização: Espera por Gravidade", fontsize=16, fontweight='bold')
    ax3.set_ylabel("Horas de Espera (Média)")
    ax3.set_xlabel("Nível de Gravidade (1=Crítico ... 4=Eletivo)")
    
    for i in ax3.containers:
        ax3.bar_label(i, fmt='%.1f h', padding=3)

    # ==========================================
    # 4. Predição vs Realidade (Meio Direita)
    # ==========================================
    ax4 = fig.add_subplot(gs[1, 2:4])
    
    # CORREÇÃO DO ERRO DE AMOSTRAGEM:
    # Se tiver menos de 40 linhas, pega todas. Se tiver mais, pega 40.
    n_amostra = min(40, len(df_ml))
    
    df_vis = df_ml.sample(n=n_amostra, random_state=42).sort_values('paciente_id').reset_index(drop=True)
    x = np.arange(len(df_vis))
    
    # Conversão Numpy Explícita
    y_real = df_vis['los_real_dias'].to_numpy()
    y_pred = df_vis['los_predito_dias'].to_numpy()
    
    ax4.plot(x, y_real, 'o-', color='#27ae60', label='Real (Observado)', markersize=6, lw=1)
    ax4.plot(x, y_pred, 'x--', color='#2980b9', label='Predito (AI)', markersize=6, lw=1)
    ax4.fill_between(x, y_real, y_pred, color='gray', alpha=0.1, label='Erro de Predição')
    
    ax4.set_title(f"Precisão do Modelo: Dias Reais vs Previstos (Amostra n={n_amostra})", fontsize=16, fontweight='bold')
    ax4.set_ylabel("Dias de Internação")
    ax4.legend()

    # ==========================================
    # 5. Comprovação Científica (Rodapé)
    # ==========================================
    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis('off')
    
    # Retângulo de Fundo
    rect = plt.Rectangle((0, 0), 1, 1, facecolor='#f0f3f4', transform=ax5.transAxes, zorder=-1, edgecolor='#bdc3c7')
    ax5.add_patch(rect)
    
    if not df_oracle.empty:
        media_ml = df_ml['espera_horas'].mean()
        media_oracle = df_oracle['espera_oracle'].mean()
        delta = media_ml - media_oracle
        pct = (delta / media_ml) * 100 if media_ml > 0 else 0
        
        texto_conclusao = (
            f"VALIDAÇÃO CIENTÍFICA (BENCHMARKING)\n"
            f"-----------------------------------\n"
            f"• Cenário AI (XGBoost + NSGA-II):  {media_ml:.1f} horas de espera média (Incerteza Realista)\n"
            f"• Cenário Oracle (Informação Perfeita): {media_oracle:.1f} horas de espera média (Limite Teórico)\n\n"
            f"CONCLUSÃO: O sistema atingiu uma eficiência de {100-pct:.1f}% em relação ao ótimo teórico.\n"
            f"O 'Custo da Incerteza' (diferença causada pelo erro de predição do modelo) foi de apenas {delta:.1f} horas.\n"
            f"Isso comprova que a lógica de otimização é sólida e o modelo preditivo é robusto o suficiente para gerar ganhos operacionais."
        )
        
        ax5.text(0.05, 0.5, texto_conclusao, fontsize=14, va='center', family='monospace', color='#2c3e50')

    # Salvar
    plt.savefig(DASHBOARD_DIR / "DASHBOARD_FINAL_DEFESA.png", dpi=300, bbox_inches='tight')
    logger.info(f"Dashboard final salvo em {DASHBOARD_DIR}")

def main():
    logger.info("Gerando Dashboard Final...")
    df_ml, df_oracle = carregar_dados()
    gerar_dashboard(df_ml, df_oracle)

if __name__ == "__main__":
    main()