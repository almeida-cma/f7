import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
import warnings

warnings.filterwarnings('ignore')

# Config
DADOS_DIR = Path("dados_processados")
RELATORIOS_DIR = Path("relatorios")

def auditar_maio():
    arquivo = DADOS_DIR / "dataset_simulacao_maio2025.csv"
    if not arquivo.exists():
        print("Arquivo não encontrado.")
        return

    df = pd.read_csv(arquivo)
    print(f"--- AUDITORIA DO DATASET DE TESTE (MAIO/2025) ---")
    print(f"Total de Pacientes: {len(df)}")
    
    # Estatísticas
    print("\n1. Gravidade Original (Do ETL):")
    print(df['gravidade_gi'].value_counts().sort_index())
    
    print("\n2. Indicador UTI:")
    if 'PRECISA_UTI' in df.columns:
        print(df['PRECISA_UTI'].value_counts())

    # Gráficos (CORRIGIDOS PARA NUMPY)
    plt.figure(figsize=(12, 5))
    
    # Gráfico 1: Gravidade
    plt.subplot(1, 2, 1)
    # Convertendo para numpy explícito
    x_grav = df['gravidade_gi'].to_numpy()
    sns.countplot(x=x_grav, palette='viridis', hue=x_grav, legend=False)
    plt.title("Mix de Gravidade Original")
    plt.xlabel("Nível (1=Crítico)")
    
    # Gráfico 2: Histograma LOS
    plt.subplot(1, 2, 2)
    # Convertendo para numpy explícito
    x_los = df['LOS_DIAS'].to_numpy()
    # Usando Matplotlib puro para evitar erro do Seaborn antigo
    plt.hist(x_los, bins=30, color='orange', edgecolor='black', alpha=0.7)
    plt.title("Distribuição do Tempo de Permanência Real")
    plt.xlabel("Dias")
    plt.xlim(0, 30)
    
    plt.tight_layout()
    plt.savefig(RELATORIOS_DIR / "auditoria_diversidade_maio.png")
    print("\nGráfico salvo em relatorios/auditoria_diversidade_maio.png")

if __name__ == "__main__":
    auditar_maio()