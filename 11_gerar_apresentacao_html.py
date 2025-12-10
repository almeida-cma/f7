import os
from pathlib import Path

# --- CONFIGURAÇÕES ---
OUTPUT_FILE = "index.html"

# Conteúdo HTML/CSS/JS injetado via Python
HTML_CONTENT = """
<!DOCTYPE html>
<html lang="pt-br">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Defesa de Projeto: Gestão Inteligente de Leitos</title>
    <style>
        :root {
            --bg-color: #1a1a1a;
            --text-color: #f0f0f0;
            --accent: #00d2ff;
            --accent-danger: #ff4757;
            --accent-success: #2ed573;
            --slide-padding: 40px;
        }

        body {
            margin: 0;
            padding: 0;
            font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            overflow: hidden; /* Slide behavior */
        }

        /* Container dos Slides */
        .slides-container {
            width: 100vw;
            height: 100vh;
            position: relative;
        }

        .slide {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            opacity: 0;
            transition: opacity 0.5s ease-in-out, transform 0.5s ease;
            transform: translateX(100px);
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            padding: var(--slide-padding);
            box-sizing: border-box;
            pointer-events: none; /* Click through inactive slides */
        }

        .slide.active {
            opacity: 1;
            transform: translateX(0);
            pointer-events: all;
            z-index: 10;
        }

        /* Tipografia Datashow Friendly */
        h1 { font-size: 3.5rem; text-transform: uppercase; letter-spacing: 2px; color: var(--accent); margin-bottom: 20px; text-align: center; }
        h2 { font-size: 2.5rem; color: #fff; border-bottom: 3px solid var(--accent); padding-bottom: 10px; margin-bottom: 30px; }
        h3 { font-size: 1.8rem; color: #ccc; margin-top: 0; }
        p, li { font-size: 1.4rem; line-height: 1.6; color: #ddd; max-width: 900px; }
        strong { color: #fff; font-weight: bold; }
        
        .highlight { color: var(--accent); font-weight: bold; }
        .danger { color: var(--accent-danger); font-weight: bold; }
        .success { color: var(--accent-success); font-weight: bold; }

        /* Layouts Específicos */
        .grid-2 {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 40px;
            width: 90%;
            height: 70%;
            align-items: center;
        }

        .img-box {
            width: 100%;
            height: 100%;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            background: rgba(255,255,255,0.05);
            border-radius: 10px;
            padding: 10px;
            border: 1px solid #333;
        }

        .img-box img {
            max-width: 100%;
            max-height: 60vh;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
            border-radius: 5px;
        }

        .caption {
            margin-top: 10px;
            font-size: 1rem;
            color: #aaa;
            font-style: italic;
        }

        /* Cards de Fluxo */
        .pipeline-flow {
            display: flex;
            gap: 20px;
            margin-top: 40px;
        }
        .flow-step {
            background: #333;
            padding: 20px;
            border-radius: 8px;
            border-top: 4px solid var(--accent);
            width: 250px;
        }
        .flow-step h4 { color: var(--accent); margin-bottom: 10px; font-size: 1.2rem; }
        .flow-step p { font-size: 1rem; }

        /* Controles de Navegação */
        .controls {
            position: fixed;
            bottom: 20px;
            right: 20px;
            display: flex;
            gap: 10px;
            z-index: 100;
        }
        .btn {
            background: #333;
            color: white;
            border: none;
            padding: 15px 25px;
            font-size: 1.2rem;
            cursor: pointer;
            border-radius: 5px;
            transition: background 0.3s;
        }
        .btn:hover { background: var(--accent); color: #000; }

        .progress-bar {
            position: fixed;
            bottom: 0;
            left: 0;
            height: 5px;
            background: var(--accent);
            width: 0%;
            transition: width 0.3s;
            z-index: 100;
        }

        /* Tabela Bonita */
        table { width: 100%; border-collapse: collapse; margin-top: 20px; font-size: 1.2rem; }
        th { background: #333; color: var(--accent); padding: 15px; text-align: left; }
        td { border-bottom: 1px solid #444; padding: 15px; }
        tr:hover { background: #2a2a2a; }

    </style>
</head>
<body>

    <div class="progress-bar" id="progressBar"></div>

    <div class="slides-container">

        <!-- SLIDE 1: CAPA -->
        <div class="slide active" id="slide1">
            <h1>Gestão Inteligente de Leitos</h1>
            <h3>Otimização Hospitalar via Machine Learning (XGBoost) e Algoritmos Genéticos (NSGA-II)</h3>
            <p style="margin-top: 50px; font-size: 1.2rem; color: #888;">Protótipo de Engenharia de Dados em Saúde</p>
            <p>Utilize as setas ⬅️ ➡️ para navegar</p>
        </div>

        <!-- SLIDE 2: O FLUXO DE DADOS -->
        <div class="slide" id="slide2">
            <h2>1. Pipeline de Dados (ETL)</h2>
            <div class="pipeline-flow">
                <div class="flow-step">
                    <h4>📥 Coleta (SIH-SUS)</h4>
                    <p>Dados reais de Juiz de Fora (313670).</p>
                    <p><strong>Período Treino:</strong> Jan/2023 a Abr/2025</p>
                    <p><strong>Período Teste:</strong> Maio/2025 (Holdout)</p>
                </div>
                <div class="flow-step">
                    <h4>🛠️ Engenharia</h4>
                    <p>Variáveis coletadas:</p>
                    <ul style="font-size: 0.9rem; padding-left: 20px;">
                        <li>Idade, Sexo</li>
                        <li>Diagnóstico (CID)</li>
                        <li><strong>Complexidade:</strong> Proc. Solicitado, Comorbidades, Marcação UTI.</li>
                    </ul>
                </div>
                <div class="flow-step">
                    <h4>🧠 Inteligência (ML)</h4>
                    <p>Modelo <strong>XGBoost</strong> com transformação Logarítmica.</p>
                    <p>Objetivo: Prever o tempo de alta (LOS).</p>
                </div>
                <div class="flow-step">
                    <h4>⚖️ Otimização</h4>
                    <p>Algoritmo <strong>NSGA-II</strong>.</p>
                    <p>Minimizar Risco vs Maximizar Ocupação.</p>
                </div>
            </div>
        </div>

        <!-- SLIDE 3: O MODELO ML -->
        <div class="slide" id="slide3">
            <h2>2. Performance do Modelo Preditivo</h2>
            <div class="grid-2">
                <div>
                    <h3>Acurácia em Dados Reais</h3>
                    <p>O modelo foi validado com dados nunca vistos de Maio/2025.</p>
                    <br>
                    <ul>
                        <li><strong>MAE (Erro Médio):</strong> <span class="highlight">2.09 dias</span></li>
                        <li><strong>R² (Explicabilidade):</strong> 31% (Alto para dados adm.)</li>
                    </ul>
                    <p style="margin-top: 20px; font-size: 1rem; color: #aaa;">
                        A aplicação da transformação Logarítmica foi crucial para lidar com a "cauda longa" de internações muito curtas ou muito longas.
                    </p>
                </div>
                <div class="img-box">
                    <img src="graficos/desvio_ml_vs_real_maio.png" alt="Gráfico de Desvio ML vs Real" onerror="this.src='https://via.placeholder.com/600x400?text=Execute+Script+2+para+Gerar+Grafico'">
                    <div class="caption">Verde: Realidade | Azul: Previsão da IA (Tracejado)</div>
                </div>
            </div>
        </div>

        <!-- SLIDE 4: O CENÁRIO DE TESTE -->
        <div class="slide" id="slide4">
            <h2>3. O Cenário de Simulação (Maio 2025)</h2>
            <p>Para provar a robustez do sistema, criamos um cenário de <span class="danger">Estresse Operacional</span>.</p>
            
            <div style="background: #2a2a2a; padding: 30px; border-radius: 10px; margin-top: 30px; border: 1px solid #444;">
                <h3 style="color: var(--accent);">Parâmetros do Teste:</h3>
                <ul>
                    <li><strong>Demanda Real:</strong> 200 Pacientes (Amostra de Maio/25)</li>
                    <li><strong>Recurso Escasso:</strong> <span class="danger">20 Leitos</span> (Capacidade Limitada)</li>
                    <li><strong>Horizonte:</strong> 720 Horas (30 Dias)</li>
                </ul>
            </div>
            <p style="margin-top: 20px;">
                Neste cenário, a demanda (Lei de Little) exige cerca de 30 leitos. 
                Com apenas 20, o sistema é forçado a criar filas, permitindo testar a inteligência de priorização.
            </p>
        </div>

        <!-- SLIDE 5: BATALHA DOS MUNDOS (VISUAL) -->
        <div class="slide" id="slide5">
            <h2>4. Comparativo Visual: Cronogramas</h2>
            <div style="display: flex; flex-direction: column; gap: 20px; width: 90%; height: 80%;">
                <div class="img-box" style="flex: 1;">
                    <h4 style="margin: 0; color: var(--accent-success);">Mundo ORACLE (Informação Perfeita)</h4>
                    <img src="graficos/GANTT_CRONOGRAMA_FINAL.png" style="max-height: 30vh;" onerror="this.style.display='none';">
                </div>
                <div class="img-box" style="flex: 1;">
                    <h4 style="margin: 0; color: var(--accent-danger);">Mundo ML (Realista com Incerteza)</h4>
                    <img src="graficos/GANTT_CRONOGRAMA_ML_REALISTA.png" style="max-height: 30vh;" onerror="this.style.display='none';">
                </div>
            </div>
        </div>

        <!-- SLIDE 6: RESULTADOS MATEMÁTICOS -->
        <div class="slide" id="slide6">
            <h2>5. Resultados Definitivos (KPIs)</h2>
            <p>O impacto da incerteza da IA na operação hospitalar:</p>
            
            <table>
                <thead>
                    <tr>
                        <th>Indicador</th>
                        <th>Mundo ML (Real)</th>
                        <th>Mundo Oracle (Ideal)</th>
                        <th>Impacto (Diferença)</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>Vazão (Pacientes Atendidos)</strong></td>
                        <td class="danger">164</td>
                        <td class="success">171</td>
                        <td class="danger">-7 Pacientes</td>
                    </tr>
                    <tr>
                        <td>Espera Média</td>
                        <td>17.5 h</td>
                        <td>15.6 h</td>
                        <td>+1.9 h</td>
                    </tr>
                    <tr>
                        <td>Pior Espera</td>
                        <td>233 h</td>
                        <td>210 h</td>
                        <td>+23 h</td>
                    </tr>
                    <tr>
                        <td>Pacientes "Presos" (>30 dias)</td>
                        <td>18</td>
                        <td>16</td>
                        <td>+2</td>
                    </tr>
                </tbody>
            </table>

            <div style="margin-top: 30px; border-left: 5px solid var(--accent); padding-left: 20px;">
                <h3>Conclusão Científica:</h3>
                <p>O erro de predição (RMSE) custou ao hospital a <strong>perda de 7 atendimentos</strong> no mês.</p>
                <p>No entanto, a lógica de otimização se manteve: Pacientes <span class="highlight">Grave (G2)</span> esperaram 10h, enquanto <span class="highlight">Eletivos (G4)</span> esperaram 12h. O sistema priorizou corretamente.</p>
            </div>
        </div>

        <!-- SLIDE 7: CAUSA RAIZ -->
        <div class="slide" id="slide7">
            <h2>6. Diagnóstico: Por que perdemos 7 pacientes?</h2>
            <div class="grid-2">
                <div class="img-box">
                    <img src="resultados_otimizacao/2_Impacto_Erro_IA.png" alt="Erro IA vs Atraso" onerror="this.src='https://via.placeholder.com/500?text=Rode+Script+10'">
                </div>
                <div>
                    <h3>A "Zona de Perigo"</h3>
                    <p>O gráfico ao lado (Scatter Plot) mostra a correlação fatal:</p>
                    <p>Sempre que a IA <strong>Subestima</strong> a permanência (lado esquerdo, erro negativo), o atraso na fila dispara.</p>
                    <br>
                    <p class="danger">Exemplo Real (Paciente 123740):</p>
                    <ul>
                        <li>IA Previu: 12 dias</li>
                        <li>Realidade: 28 dias</li>
                        <li>Resultado: Travou o Leito 4 por 16 dias extras não planejados.</li>
                    </ul>
                </div>
            </div>
        </div>

        <!-- SLIDE 8: DASHBOARD FINAL -->
        <div class="slide" id="slide8">
            <h2>7. Visão Consolidada (Dashboard)</h2>
            <div class="img-box" style="height: 80vh;">
                <img src="dashboard/DASHBOARD_FINAL_DEFESA.png" style="max-height: 80vh;" onerror="this.src='https://via.placeholder.com/800x600?text=Rode+Script+4'">
            </div>
        </div>

        <!-- SLIDE 9: ENCERRAMENTO -->
        <div class="slide" id="slide9">
            <h1>Projeto Concluído</h1>
            <p>O protótipo demonstrou que a Otimização via NSGA-II é viável e eficaz para triagem,</p>
            <p>mas que a eficiência operacional final depende diretamente da acurácia do modelo preditivo.</p>
            <br><br>
            <h3 style="color: var(--accent);">Próximos Passos:</h3>
            <p>Refinar o modelo ML com dados clínicos (Sinais Vitais) para reduzir o erro de subestimação.</p>
        </div>

    </div>

    <!-- NAVEGAÇÃO -->
    <div class="controls">
        <button class="btn" onclick="prevSlide()">❮ Anterior</button>
        <button class="btn" onclick="nextSlide()">Próximo ❯</button>
    </div>

    <script>
        let currentSlide = 0;
        const slides = document.querySelectorAll('.slide');
        const progressBar = document.getElementById('progressBar');

        function showSlide(index) {
            if (index < 0) index = 0;
            if (index >= slides.length) index = slides.length - 1;
            
            slides[currentSlide].classList.remove('active');
            slides[index].classList.add('active');
            
            currentSlide = index;
            updateProgress();
        }

        function nextSlide() {
            showSlide(currentSlide + 1);
        }

        function prevSlide() {
            showSlide(currentSlide - 1);
        }

        function updateProgress() {
            const progress = ((currentSlide + 1) / slides.length) * 100;
            progressBar.style.width = progress + '%';
        }

        // Keyboard Navigation
        document.addEventListener('keydown', (e) => {
            if (e.key === 'ArrowRight') nextSlide();
            if (e.key === 'ArrowLeft') prevSlide();
        });

        // Initialize
        updateProgress();
    </script>
</body>
</html>
"""

def gerar_html():
    print(f"Gerando arquivo de apresentação: {OUTPUT_FILE}...")
    try:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write(HTML_CONTENT)
        print(f"SUCESSO! Abra o arquivo '{OUTPUT_FILE}' no seu navegador para ver a apresentação.")
    except Exception as e:
        print(f"Erro ao salvar arquivo: {e}")

if __name__ == "__main__":
    gerar_html()