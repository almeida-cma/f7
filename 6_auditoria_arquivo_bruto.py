import pandas as pd
import numpy as np
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURAÇÃO ---
ARQUIVO_ALVO = Path(r"D:\2025\UFJF\ETLSIH\ETLSIH.ST_MG_2025_5_t.csv")

def auditar_detalhes():
    print(f"===========================================================")
    print(f"AUDITORIA PROFUNDA: {ARQUIVO_ALVO.name}")
    print(f"===========================================================\n")
    
    if not ARQUIVO_ALVO.exists():
        print("ERRO: Arquivo não encontrado.")
        return

    # Colunas essenciais para determinar gravidade
    cols = [
        'MUNIC_MOV', 'DT_INTER', 'IDADE', 'DIAG_PRINC', 
        'MARCA_UTI', 'UTI_MES_TO', # Dados de UTI
        'CAR_INT', # Caráter da internação (Eletivo/Urgência)
        'PROC_SOLIC', 'DIAGSEC1'
    ]
    
    try:
        df = pd.read_csv(ARQUIVO_ALVO, encoding='latin-1', sep=',', usecols=lambda c: c in cols, low_memory=False)
    except Exception as e:
        print(f"Erro de leitura: {e}")
        return

    # Filtro Juiz de Fora
    df_jf = df[df['MUNIC_MOV'] == 313670].copy()
    
    if df_jf.empty:
        print("Nenhum registro de Juiz de Fora (313670) encontrado.")
        return

    print(f"Total de Pacientes (JF): {len(df_jf)}")
    
    # ---------------------------------------------------------
    # 1. ANÁLISE DE UTI (Onde está o gargalo?)
    # ---------------------------------------------------------
    print(f"\n[1] DETALHAMENTO DE UTI (MARCA_UTI)")
    print("Códigos comuns: 74=Adulto, 75=Neonatal, 76=Pediátrica, etc.")
    
    if 'MARCA_UTI' in df_jf.columns:
        # Conta valores não nulos
        com_uti = df_jf['MARCA_UTI'].notna().sum()
        sem_uti = df_jf['MARCA_UTI'].isna().sum()
        print(f"   - Pacientes COM marcação de UTI: {com_uti} ({com_uti/len(df_jf):.1%})")
        print(f"   - Pacientes SEM marcação de UTI: {sem_uti} ({sem_uti/len(df_jf):.1%})")
        
        if com_uti > 0:
            print("\n   Top Tipos de UTI Encontrados:")
            print(df_jf['MARCA_UTI'].value_counts().head(10).to_string())
    else:
        print("   Colula MARCA_UTI não existe.")

    # ---------------------------------------------------------
    # 2. ANÁLISE CLÍNICA (CIDs)
    # ---------------------------------------------------------
    print(f"\n[2] PERFIL CLÍNICO (DIAG_PRINC)")
    df_jf['CID_CAPITULO'] = df_jf['DIAG_PRINC'].astype(str).str[0]
    
    print("   Distribuição por Capítulo do CID (Top 5):")
    top_caps = df_jf['CID_CAPITULO'].value_counts(normalize=True).head(5)
    mapa_cid = {
        'I': 'Circulatório (Cor)', 'J': 'Respiratório', 'K': 'Digestivo', 
        'O': 'Gravidez/Parto', 'S': 'Trauma/Lesões', 'C': 'Câncer'
    }
    for cap, pct in top_caps.items():
        desc = mapa_cid.get(cap, 'Outros')
        print(f"   - Cap {cap} ({desc}): {pct:.1%}")

    print("\n   Top 5 Diagnósticos Específicos:")
    print(df_jf['DIAG_PRINC'].value_counts().head(5).to_string())

    # ---------------------------------------------------------
    # 3. CARÁTER DE INTERNAÇÃO (Urgência vs Eletivo)
    # ---------------------------------------------------------
    print(f"\n[3] CARÁTER DE ATENDIMENTO (CAR_INT)")
    print("01=Eletivo, 02=Urgência")
    if 'CAR_INT' in df_jf.columns:
        print(df_jf['CAR_INT'].value_counts(dropna=False).to_string())
    
    # ---------------------------------------------------------
    # 4. SIMULAÇÃO DE GRAVIDADE (A "Prova Real")
    # ---------------------------------------------------------
    print(f"\n[4] SIMULAÇÃO DE GRAVIDADE (Aplicando regras do Script 1)")
    print("Calculando...")
    
    # Recriando a lógica exata do ETL
    df_jf['PRECISA_UTI'] = df_jf['MARCA_UTI'].notna().astype(int)
    df_jf['CID_CATEGORIA'] = df_jf['DIAG_PRINC'].astype(str).str[:3]
    df_jf['IDADE'] = pd.to_numeric(df_jf['IDADE'], errors='coerce').fillna(0)
    
    # Contagem de comorbidades (simulada se só tiver DIAGSEC1)
    if 'DIAGSEC1' in df_jf.columns:
        df_jf['TEM_COMORBIDADE'] = df_jf['DIAGSEC1'].notna().astype(int)
    else:
        df_jf['TEM_COMORBIDADE'] = 0

    def classificar_teste(row):
        # Regra 1: UTI
        if row['PRECISA_UTI'] == 1: return 1, "Marcado como UTI"
        
        # Regra 2: CIDs Críticos
        cid = str(row['CID_CATEGORIA'])
        if cid.startswith(('I21', 'I22', 'I60', 'A41', 'J96', 'R57')): 
            return 1, "CID Crítico (Infarto/Sepse/AVC)"
            
        # Regra 3: Idade + Comorbidade
        if row['IDADE'] >= 75 and row['TEM_COMORBIDADE'] == 1:
            return 2, "Idoso (>75) com Comorbidade"
            
        # Regra 4: Eletivo
        if str(row['CAR_INT']) == '01':
            return 4, "Caráter Eletivo (01)"
            
        return 3, "Caso Padrão/Prioritário"

    # Aplica a função e expande o resultado
    resultados = df_jf.apply(classificar_teste, axis=1)
    df_jf['GRAVIDADE_SIMULADA'] = [x[0] for x in resultados]
    df_jf['MOTIVO_GRAVIDADE'] = [x[1] for x in resultados]
    
    print("\n   DISTRIBUIÇÃO FINAL PREVISTA:")
    counts = df_jf['GRAVIDADE_SIMULADA'].value_counts().sort_index()
    total = len(df_jf)
    for g, qtd in counts.items():
        print(f"   - Gravidade {g}: {qtd} pacientes ({qtd/total:.1%})")
        
    print("\n   POR QUE ELES SÃO GRAVIDADE 1? (Motivos para G1):")
    motivos_g1 = df_jf[df_jf['GRAVIDADE_SIMULADA'] == 1]['MOTIVO_GRAVIDADE'].value_counts()
    print(motivos_g1.to_string())

if __name__ == "__main__":
    auditar_detalhes()