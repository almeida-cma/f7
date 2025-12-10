import pandas as pd
import numpy as np
from pathlib import Path
import logging
import joblib
import matplotlib.pyplot as plt
import warnings

# Importações Específicas do Pymoo (Otimização Multiobjetivo)
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.config import Config

# --- CONFIGURAÇÕES DO AMBIENTE ---
# Desativa avisos de compilação do Pymoo e warnings do Pandas
Config.warnings['not_compiled'] = False
warnings.filterwarnings('ignore')

# Definição de Diretórios
DADOS_DIR = Path("dados_processados")
MODELO_DIR = Path("modelo_salvo")
RELATORIOS_DIR = Path("relatorios")
GRAFICOS_DIR = Path("graficos")

# Garante que as pastas existam
for p in [DADOS_DIR, MODELO_DIR, RELATORIOS_DIR, GRAFICOS_DIR]:
    p.mkdir(exist_ok=True)

# Configuração de Logs
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- PARÂMETROS DA SIMULAÇÃO (CENÁRIO DE ESTRESSE) ---
NUM_LEITOS = 20            #LEITOS_ALTERAR
# Horizonte de 30 dias (720 horas)
HORIZONTE_HORAS = 720      
# Aumentado para 200 pacientes para garantir superlotação
NUM_PACIENTES_SIMULACAO = 200 

# --- CLASSE DO PROBLEMA DE OTIMIZAÇÃO (PYMOO) ---
class ProblemaAlocacaoML(ElementwiseProblem):
    """
    Define o problema de alocação de leitos para o algoritmo genético NSGA-II.
    O objetivo é decidir o momento ideal de internação para minimizar riscos e maximizar eficiência.
    """
    def __init__(self, pacientes_fila, leitos_estado, hora_atual):
        self.pacientes = pacientes_fila
        self.leitos_iniciais = np.array(leitos_estado)
        self.hora_atual = hora_atual
        
        # Definição do espaço de busca:
        # n_var: Número de variáveis de decisão (uma por paciente na fila)
        # n_obj: Número de objetivos (Risco e Ocupação)
        # xl / xu: Limites inferior e superior para a hora de início (janela de 72h)
        super().__init__(
            n_var=len(pacientes_fila), 
            n_obj=2, 
            xl=hora_atual, 
            xu=hora_atual + 72
        )

    def _evaluate(self, x, out, *args, **kwargs):
        """
        Função de avaliação de cada indivíduo (solução) da população.
        """
        leitos_sim = self.leitos_iniciais.copy()
        penalidade_risco = 0.0
        horas_ocupadas = 0.0
        
        # A ordem de alocação segue a ordem sugerida pelos genes (x)
        ordem_execucao = np.argsort(x)
        
        for idx in ordem_execucao:
            p = self.pacientes[idx]
            inicio_desejado = x[idx]
            
            # Encontra o leito que libera mais cedo
            idx_leito = np.argmin(leitos_sim)
            liberacao_leito = leitos_sim[idx_leito]
            
            # O Planejamento é feito com a DURAÇÃO ESTIMADA (Predição do ML)
            duracao = p['duracao_estimada_horas']
            
            # O início real respeita: Hora Atual, Liberação do Leito e Chegada do Paciente
            inicio_real = max(self.hora_atual, liberacao_leito, p['chegada'])
            # O algoritmo pode sugerir adiar (inicio_desejado), mas nunca adiantar impossivelmente
            inicio_real = max(inicio_real, int(inicio_desejado))
            
            fim_planejado = inicio_real + duracao
            leitos_sim[idx_leito] = fim_planejado
            
            # Cálculo do Objetivo 1: Risco Clínico (Espera * Peso da Gravidade)
            espera = inicio_real - p['chegada']
            
            # Pesos exponenciais para priorizar casos graves
            if p['gravidade'] == 1: peso = 1000  # Crítico
            elif p['gravidade'] == 2: peso = 100 # Urgente
            elif p['gravidade'] == 3: peso = 10  # Prioritário
            else: peso = 1                       # Eletivo
            
            penalidade_risco += (espera * peso)
            
            # Cálculo do Objetivo 2: Eficiência (Ocupação dentro da janela de 72h)
            janela_fim = self.hora_atual + 72
            if inicio_real < janela_fim:
                horas_ocupadas += (min(janela_fim, fim_planejado) - max(self.hora_atual, inicio_real))
        
        # Meta: Manter 95% de ocupação (evitar leitos parados em crise)
        cap_total = len(self.leitos_iniciais) * 72
        target_ocup = cap_total * 0.95 
        desvio_ocup = abs(target_ocup - horas_ocupadas)
        
        # Retorna os dois objetivos para o otimizador
        out["F"] = [penalidade_risco, desvio_ocup]

# --- FUNÇÃO HELPER PARA RODAR O NSGA-II ---
def executar_nsga2(fila, leitos, hora):
    """
    Configura e executa o algoritmo genético para um lote de pacientes.
    """
    problema = ProblemaAlocacaoML(fila, leitos, hora)
    
    algoritmo = NSGA2(
        pop_size=50,                  # Tamanho da população
        crossover=SBX(prob=0.9, eta=15), # Cruzamento agressivo
        mutation=PM(prob=0.2, eta=20),   # Mutação frequente para diversidade
        sampling=IntegerRandomSampling(),
        eliminate_duplicates=True
    )
    
    # Executa por 50 gerações
    res = minimize(
        problema, 
        algoritmo, 
        get_termination("n_gen", 50), 
        verbose=False
    )
    
    # Retorna a melhor solução encontrada (focada em minimizar risco)
    if res.X is not None and len(res.X) > 0:
        idx_best = np.argmin(res.F[:, 0]) # Índice do menor risco
        return res.X[idx_best]
    
    return None

# --- FUNÇÃO PRINCIPAL (MAIN) ---
def main():
    logger.info("--- INICIANDO SIMULAÇÃO COMPLETA: MUNDO ML (CENÁRIO REALISTA) ---")
    logger.info(f"Parâmetros: Leitos={NUM_LEITOS}, Pacientes={NUM_PACIENTES_SIMULACAO}")

    # 1. Carregamento de Dados e Modelo
    try:
        df_maio = pd.read_csv(DADOS_DIR / "dataset_simulacao_maio2025.csv")
        modelo = joblib.load(MODELO_DIR / "modelo_xgboost_temporal.pkl")
        logger.info("Dados de Maio/2025 e Modelo XGBoost carregados com sucesso.")
    except FileNotFoundError as e:
        logger.error(f"Arquivo crítico não encontrado: {e}. Verifique o ETL.")
        return

    # 2. Amostragem Aleatória (Respeitando o limite disponível)
    if len(df_maio) >= NUM_PACIENTES_SIMULACAO:
        df_amostra = df_maio.sample(n=NUM_PACIENTES_SIMULACAO, random_state=42).copy()
    else:
        logger.warning(f"Atenção: Apenas {len(df_maio)} pacientes disponíveis. Usando todos.")
        df_amostra = df_maio.copy()

    # 3. Preparação das Features e Predição (CRÍTICO: TIPAGEM ESTRITA)
    logger.info("Preparando features e realizando predição...")
    
    # Lista exata de features usadas no treinamento
    feat_num = ['IDADE', 'gravidade_gi', 'ESCORE_COMPLEXIDADE', 'QTD_COMORBIDADES']
    feat_cat = ['CID_CATEGORIA', 'CID_CAPITULO', 'SEXO', 'GRUPO_PROCEDIMENTO', 'PRECISA_UTI', 'PACIENTE_VIAJANTE']
    
    # Preenchimento de Nulos e Conversão de Tipos (Evita erro do OneHotEncoder)
    for col in feat_num:
        if col not in df_amostra.columns: 
            df_amostra[col] = 0
        df_amostra[col] = pd.to_numeric(df_amostra[col], errors='coerce').fillna(0)

    for col in feat_cat:
        if col not in df_amostra.columns:
            # Se a coluna não existe (ex: GRUPO_PROCEDIMENTO), cria padrão
            valor_padrao = '00' if col == 'GRUPO_PROCEDIMENTO' else 'NDA'
            df_amostra[col] = valor_padrao
        else:
            # Se existe, preenche nulos
            valor_padrao = '00' if col == 'GRUPO_PROCEDIMENTO' else 'NDA'
            df_amostra[col] = df_amostra[col].fillna(valor_padrao)
        
        # Converte tudo para string para o Encoder não falhar
        df_amostra[col] = df_amostra[col].astype(str)
        
        # Limpeza extra: Remove '.0' de strings que eram floats (ex: "1.0" -> "1")
        if col in ['PRECISA_UTI', 'PACIENTE_VIAJANTE']:
             df_amostra[col] = df_amostra[col].apply(lambda x: x.split('.')[0])

    # Predição Logarítmica
    try:
        los_predito_log = modelo.predict(df_amostra[feat_num + feat_cat])
    except Exception as e:
        logger.error(f"Erro durante a predição do modelo: {e}")
        return

    # Conversão Inversa (Log -> Dias Reais)
    los_predito_dias = np.expm1(los_predito_log)
    df_amostra['LOS_PREDITO_ML'] = np.maximum(1, los_predito_dias) # Mínimo 1 dia
    
    # --- RECÁLCULO DE GRAVIDADE (SIMULAÇÃO DE DIVERSIDADE) ---
    # Garante que teremos pacientes de Gravidade 1, 2, 3 e 4 para testar o algoritmo
    def recalcular_gravidade_estresse(row):
        score = 0
        
        # 1. Idade (Idoso frágil = mais grave)
        if row['IDADE'] >= 80: score += 2
        elif row['IDADE'] >= 60: score += 1
        
        # 2. Complexidade do Procedimento (Cirurgias complexas)
        proc = str(row['GRUPO_PROCEDIMENTO'])
        if proc == '04': score += 2 # Cirúrgico
        
        # 3. Tempo Previsto (Longa permanência = caso complexo)
        if row['LOS_PREDITO_ML'] > 10: score += 2
        elif row['LOS_PREDITO_ML'] > 5: score += 1
        
        # 4. Comorbidades
        if row['QTD_COMORBIDADES'] >= 2: score += 2
        
        # Classificação Final (Distribuição Forçada)
        if score >= 5: return 1    # Extremo (Prioridade Absoluta)
        if score >= 3: return 2    # Grave
        if score >= 1: return 3    # Moderado
        return 4                   # Estável (Pode esperar mais)

    df_amostra['gravidade_gi'] = df_amostra.apply(recalcular_gravidade_estresse, axis=1)

    # 4. Geração de Chegadas (Distribuição de Poisson)
    # Calcula lambda para espalhar os pacientes ao longo das 720h
    lamb = len(df_amostra) / (HORIZONTE_HORAS / 24)
    chegadas = np.random.exponential(scale=(24/lamb), size=len(df_amostra))
    df_amostra['tempo_chegada'] = np.cumsum(chegadas).astype(int)
    # Garante que ninguém chegue depois do fim do mês
    df_amostra['tempo_chegada'] = df_amostra['tempo_chegada'].clip(upper=HORIZONTE_HORAS - 1)
    df_amostra = df_amostra.sort_values('tempo_chegada')

    # Salva o batch para ser usado na Validação Oracle (Script 3)
    caminho_batch = DADOS_DIR / "batch_pacientes_validacao.csv"
    df_amostra.to_csv(caminho_batch, index=False)
    logger.info(f"Batch de validação salvo em: {caminho_batch}")

    # 5. LOOP DE SIMULAÇÃO (MOTOR DE EVENTOS DISCRETOS)
    leitos_estado = [0] * NUM_LEITOS
    fila_espera = []
    resultados_simulacao = []
    
    pacientes_list = df_amostra.to_dict('records')
    idx_paciente = 0
    
    logger.info("Iniciando loop de simulação de 720 horas...")
    
    for hora in range(HORIZONTE_HORAS):
        # A. Processa Chegadas
        while idx_paciente < len(pacientes_list):
            p = pacientes_list[idx_paciente]
            if p['tempo_chegada'] == hora:
                fila_espera.append({
                    'id': p['paciente_id'],
                    'gravidade': p['gravidade_gi'],
                    'chegada': hora,
                    'duracao_estimada_horas': int(p['LOS_PREDITO_ML'] * 24),
                    'duracao_real_horas': int(p['LOS_DIAS'] * 24)
                })
                idx_paciente += 1
            else:
                break
        
        # B. Otimização (NSGA-II)
        # Aciona apenas se a fila for maior que os leitos disponíveis (Gargalo) e a cada 4h
        if len(fila_espera) > NUM_LEITOS and hora % 4 == 0:
            subset = fila_espera[:20] # Otimiza os 20 primeiros da fila
            solucao = executar_nsga2(subset, leitos_estado, hora)
            
            if solucao is not None:
                # Aplica as prioridades sugeridas pelo algoritmo
                for i, tempo_sugerido in enumerate(solucao):
                    subset[i]['prioridade_nsga'] = tempo_sugerido
            
            # Reordena a fila: Sugestão NSGA > Gravidade > Chegada
            fila_espera.sort(key=lambda x: (x.get('prioridade_nsga', 99999), x['gravidade'], x['chegada']))
            
        # C. Alocação (Processamento da Fila)
        leitos_livres_idx = [i for i, t in enumerate(leitos_estado) if t <= hora]
        
        while leitos_livres_idx and fila_espera:
            paciente = fila_espera.pop(0)
            leito_idx = leitos_livres_idx.pop(0)
            
            # --- O MOMENTO DA VERDADE (INCERTEZA) ---
            # O sistema alocou achando que duraria X (Estimado),
            # mas o leito ficará travado por Y (Real).
            fim_real = hora + paciente['duracao_real_horas']
            leitos_estado[leito_idx] = fim_real
            
            # --- SALVAMENTO DETALHADO (INCLUINDO LEITO PARA GANTT) ---
            resultados_simulacao.append({
                'paciente_id': paciente['id'],
                'leito_idx': leito_idx,          # CRÍTICO: ID do leito usado
                'inicio': hora,
                'fim': fim_real,
                'espera_horas': hora - paciente['chegada'],
                'los_predito_dias': paciente['duracao_estimada_horas'] / 24,
                'los_real_dias': paciente['duracao_real_horas'] / 24,
                'gravidade': paciente['gravidade']
            })

    # 6. Exportação dos Resultados e Gráficos
    df_res = pd.DataFrame(resultados_simulacao)
    caminho_resultado = RELATORIOS_DIR / "resultados_simulacao_ml_maio.csv"
    df_res.to_csv(caminho_resultado, index=False)
    logger.info(f"Simulação concluída. Resultados salvos em: {caminho_resultado}")
    
    # Geração do Gráfico de Desvio (Real vs Predito)
    logger.info("Gerando gráfico de desvio...")
    plt.figure(figsize=(14, 8))
    
    # Ordena por ID para visualização limpa
    df_plot = df_res.sort_values('paciente_id').reset_index(drop=True)
    
    # Conversão segura para NumPy para plotagem
    x_axis = df_plot.index.to_numpy()
    y_real = df_plot['los_real_dias'].to_numpy()
    y_pred = df_plot['los_predito_dias'].to_numpy()
    
    plt.plot(x_axis, y_real, color='green', marker='o', alpha=0.6, label='LOS Real (Observado)')
    plt.plot(x_axis, y_pred, color='blue', linestyle='--', marker='x', alpha=0.7, label='LOS Predito (XGBoost)')
    
    plt.fill_between(x_axis, y_real, y_pred, color='gray', alpha=0.15, label='Desvio (Erro de Predição)')
    
    mae_sim = np.mean(np.abs(y_real - y_pred))
    
    plt.title(f"Simulação de Estresse (Mundo ML)\nDesvio Médio Absoluto (MAE): {mae_sim:.2f} dias")
    plt.xlabel("Pacientes (Ordem de Atendimento)")
    plt.ylabel("Dias de Internação")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    caminho_grafico = GRAFICOS_DIR / "desvio_ml_vs_real_maio.png"
    plt.savefig(caminho_grafico, dpi=300)
    logger.info(f"Gráfico de desvio salvo em: {caminho_grafico}")
    logger.info("Processo finalizado com sucesso.")

if __name__ == "__main__":
    main()