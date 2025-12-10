import pandas as pd
import numpy as np
from pathlib import Path
import logging
import joblib
import warnings
import gc

# Bibliotecas de Machine Learning
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

warnings.filterwarnings('ignore')

# --- CONFIGURAÇÕES DE DIRETÓRIO ---
BASE_DIR = Path(r"D:\2025\UFJF\ETLSIH")
DADOS_PROCESSADOS_DIR = Path("dados_processados")
MODELO_DIR = Path("modelo_salvo")
RELATORIOS_DIR = Path("relatorios")
LOGS_DIR = Path("logs")

for pasta in [DADOS_PROCESSADOS_DIR, MODELO_DIR, RELATORIOS_DIR, LOGS_DIR]:
    pasta.mkdir(exist_ok=True)

# Configuração de Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / 'etl_temporal.log', mode='w', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- DATA DE CORTE ---
DATA_CORTE_INICIO_TESTE = pd.Timestamp("2025-05-01")

def carregar_arquivos_brutos():
    logger.info("Iniciando leitura dos arquivos brutos (SIH-SUS)...")
    arquivos = sorted(list(BASE_DIR.glob("ETLSIH.ST_MG_*.csv")))
    
    # Colunas de interesse baseadas no Dicionário SIH
    cols_interesse = [
        'DT_INTER', 'DT_SAIDA', 'MUNIC_MOV', 'MUNIC_RES',
        'DIAG_PRINC', 'IDADE', 'SEXO', 'CAR_INT', 
        'PROC_SOLIC', 'MARCA_UTI', 
        'DIAGSEC1', 'DIAGSEC2', 'DIAGSEC3', 'DIAGSEC4', 'DIAGSEC5', 
        'INSTRU', 'CBOR'
    ]
    
    lista_dfs = []
    for arquivo in arquivos:
        try:
            # Otimização: ler apenas header primeiro
            header = pd.read_csv(arquivo, encoding='latin-1', sep=',', nrows=0).columns.tolist()
            cols_to_load = [c for c in cols_interesse if c in header]
            
            df_chunk = pd.read_csv(
                arquivo, 
                encoding='latin-1', 
                sep=',', 
                usecols=cols_to_load,
                low_memory=False
            )
            
            col_mun = 'MUNIC_MOV' if 'MUNIC_MOV' in df_chunk.columns else 'MUNIC_RES'
            
            # Filtro JF (313670)
            if col_mun in df_chunk.columns:
                df_jf = df_chunk[df_chunk[col_mun] == 313670].copy()
                if not df_jf.empty:
                    lista_dfs.append(df_jf)
                    
        except Exception as e:
            continue

    if not lista_dfs: return pd.DataFrame()
    return pd.concat(lista_dfs, ignore_index=True)

def engenharia_features_avancada(df):
    logger.info("Aplicando engenharia de features (Log-Transformation Ready)...")
    df = df.copy()
    
    # Datas e Target
    df['DT_INTER'] = pd.to_datetime(df['DT_INTER'], format='%Y%m%d', errors='coerce')
    df['DT_SAIDA'] = pd.to_datetime(df['DT_SAIDA'], format='%Y%m%d', errors='coerce')
    df.dropna(subset=['DT_INTER', 'DT_SAIDA'], inplace=True)
    
    df['LOS_DIAS'] = (df['DT_SAIDA'] - df['DT_INTER']).dt.days
    df = df[(df['LOS_DIAS'] >= 0) & (df['LOS_DIAS'] <= 365)].copy()

    # Features Clínicas
    df['DIAG_PRINC'] = df['DIAG_PRINC'].astype(str).str.strip().str.upper()
    df['CID_CATEGORIA'] = df['DIAG_PRINC'].str[:3] 
    df['CID_CAPITULO'] = df['DIAG_PRINC'].str[:1]
    
    # Grupo de Procedimento (Proxy Complexidade)
    if 'PROC_SOLIC' in df.columns:
        df['GRUPO_PROCEDIMENTO'] = df['PROC_SOLIC'].astype(str).str.slice(0, 2).replace('nan', '00')
    else:
        df['GRUPO_PROCEDIMENTO'] = '00'

    # Contagem de Comorbidades
    cols_diagsec = [c for c in df.columns if 'DIAGSEC' in c]
    df['QTD_COMORBIDADES'] = df[cols_diagsec].notna().sum(axis=1)
    
    # Indicador UTI
    if 'MARCA_UTI' in df.columns:
        df['PRECISA_UTI'] = df['MARCA_UTI'].notna().astype(int)
    else:
        df['PRECISA_UTI'] = 0

    # Demografia
    df['IDADE'] = pd.to_numeric(df['IDADE'], errors='coerce').fillna(0).astype(int)
    
    if 'MUNIC_RES' in df.columns and 'MUNIC_MOV' in df.columns:
        df['PACIENTE_VIAJANTE'] = (df['MUNIC_RES'] != df['MUNIC_MOV']).astype(int)
    else:
        df['PACIENTE_VIAJANTE'] = 0

    # Gravidade Refinada
    def calcular_gravidade(row):
        if row['PRECISA_UTI'] == 1: return 1 
        cid = str(row['CID_CATEGORIA'])
        if cid.startswith(('I21', 'I22', 'I60', 'A41', 'J96', 'R57')): return 1
        if row['IDADE'] >= 75 and row['QTD_COMORBIDADES'] >= 1: return 2
        if str(row.get('GRUPO_PROCEDIMENTO', '')) == '04': return 2
        if str(row.get('CAR_INT', '')) == '01': return 4
        return 3

    df['gravidade_gi'] = df.apply(calcular_gravidade, axis=1)
    
    # Escore Complexidade
    df['ESCORE_COMPLEXIDADE'] = (
        (df['IDADE'] >= 60).astype(int) + 
        (df['QTD_COMORBIDADES'] >= 2).astype(int) * 2 +
        df['PRECISA_UTI'] * 3
    )

    df['paciente_id'] = range(1, len(df) + 1)
    
    features = [
        'paciente_id', 'DT_INTER', 'LOS_DIAS', 
        'IDADE', 'SEXO', 'CID_CATEGORIA', 'CID_CAPITULO', 
        'gravidade_gi', 'ESCORE_COMPLEXIDADE', 
        'GRUPO_PROCEDIMENTO', 'QTD_COMORBIDADES', 'PACIENTE_VIAJANTE', 'PRECISA_UTI'
    ]
    return df[[c for c in features if c in df.columns]]

def treinar_com_transformacao_log(df_completo):
    logger.info(f"--- FASE 1: SPLIT E TRANSFORMACAO LOGARITMICA ---")
    
    df_historico = df_completo[df_completo['DT_INTER'] < DATA_CORTE_INICIO_TESTE].copy()
    df_holdout = df_completo[df_completo['DT_INTER'] >= DATA_CORTE_INICIO_TESTE].copy()
    
    # Remove outliers extremos (>90 dias) do treino para estabilizar a curva log
    df_treino = df_historico[df_historico['LOS_DIAS'] <= 90].copy()
    
    logger.info(f"Treino: {len(df_treino)} | Holdout: {len(df_holdout)}")
    
    # Salvar para simulação
    df_historico.to_csv(DADOS_PROCESSADOS_DIR / "dataset_treino_historico.csv", index=False)
    df_holdout.to_csv(DADOS_PROCESSADOS_DIR / "dataset_simulacao_maio2025.csv", index=False)

    # Features
    feat_num = ['IDADE', 'gravidade_gi', 'ESCORE_COMPLEXIDADE', 'QTD_COMORBIDADES']
    feat_cat = ['CID_CATEGORIA', 'CID_CAPITULO', 'SEXO', 'GRUPO_PROCEDIMENTO', 'PRECISA_UTI', 'PACIENTE_VIAJANTE']
    
    # Filtrar existentes
    feat_num = [f for f in feat_num if f in df_treino.columns]
    feat_cat = [f for f in feat_cat if f in df_treino.columns]
    
    X_treino = df_treino[feat_num + feat_cat]
    # TRUQUE MATEMÁTICO: Treinar com Log(y + 1)
    # Isso transforma a distribuição cauda longa em algo mais próximo de uma Normal
    y_treino_log = np.log1p(df_treino['LOS_DIAS']) 
    
    # Pipeline
    pipeline = Pipeline([
        ('pre', ColumnTransformer([
            ('num', StandardScaler(), feat_num),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), feat_cat)
        ])),
        ('model', XGBRegressor(
            n_estimators=800,        # Aumentado de 300 para 500 (mais robustez)
            max_depth=6,             # Aumentado de 5 para 6 (captura mais nuances)
            learning_rate=0.01,      # Reduzido de 0.05 para 0.04 (aprendizado mais fino)
            subsample=0.8,           # Aumentado para 0.9 (menos aleatoriedade nas linhas)
            colsample_bytree=0.8,    # Aumentado para 0.9 (menos aleatoriedade nas colunas)
            reg_alpha=0.1,           # Aumentado ligeiramente para controle L1
            n_jobs=-1,
            random_state=42,
            objective='reg:squarederror'
        ))
    ])

    logger.info("Treinando XGBoost no domínio Logarítmico...")
    
    # Pesos (suaves, pois o Log já ajuda a equilibrar)
    weights = X_treino['gravidade_gi'].map({1: 2.0, 2: 1.5, 3: 1.0, 4: 1.0}).fillna(1.0)
    pipeline.fit(X_treino, y_treino_log, model__sample_weight=weights)
    
    # Wrapper para salvar o modelo de forma que ele já saiba fazer a inversa
    # Mas como estamos usando Pipeline puro, faremos a inversão na predição
    joblib.dump(pipeline, MODELO_DIR / "modelo_xgboost_temporal.pkl")

    # --- AVALIAÇÃO ---
    logger.info("Avaliando no Holdout (Invertendo Log para Dias)...")
    
    X_holdout = df_holdout[feat_num + feat_cat]
    y_holdout_real = df_holdout['LOS_DIAS']
    
    # Predição em Log
    y_pred_log = pipeline.predict(X_holdout)
    
    # Inverter para Dias Reais: exp(y) - 1
    y_pred_final = np.expm1(y_pred_log)
    y_pred_final = np.maximum(0, y_pred_final) # Sem dias negativos
    
    mae = mean_absolute_error(y_holdout_real, y_pred_final)
    r2 = r2_score(y_holdout_real, y_pred_final)
    rmse = np.sqrt(mean_squared_error(y_holdout_real, y_pred_final))
    
    msg = (
        f"RESULTADOS FINAIS (COM TRANSFORMAÇÃO LOGARÍTMICA):\n"
        f"MAE: {mae:.2f} dias\n"
        f"RMSE: {rmse:.2f} dias\n"
        f"R²: {r2:.4f}\n"
        f"Obs: A transformação log reduz a sensibilidade a outliers extremos."
    )
    logger.info(msg)
    
    with open(RELATORIOS_DIR / "metricas_modelo_temporal.txt", "w") as f:
        f.write(msg)

def main():
    df = carregar_arquivos_brutos()
    if not df.empty:
        df_eng = engenharia_features_avancada(df)
        treinar_com_transformacao_log(df_eng)

if __name__ == "__main__":
    main()