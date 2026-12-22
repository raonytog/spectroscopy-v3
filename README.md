# Classificação de ITU via Espectroscopia FTIR e Machine Learning (v3)

![Python](https://img.shields.io/badge/Python-Data%20Science-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2%2B-EB5B26)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7%2B-F7931E?logo=scikitlearn&logoColor=white)

Projeto de pesquisa aplicada em Machine Learning e Deep Learning para **detecção de Infecção do Trato Urinário (ITU)** a partir de espectros **FTIR de urina**, utilizando o espectro completo (`650–4000 cm⁻¹`, 1798 pontos) e validação cruzada estratificada de **10 folds**.

> **Status do repositório:** privado (pesquisa em andamento). Não contém instruções ou permissão de redistribuição pública dos dados clínicos.

---

## Principais Características Metodológicas

- **Espectro completo (`650–4000 cm⁻¹`, 1798 pontos):** evolução em relação à versão v1 (que utilizava apenas a região *fingerprint* `900–1800 cm⁻¹`, 483 pontos).
- **Validação cruzada estratificada (10 folds):** estratificação conjunta por **classe × glicosúria**, em modo clássico (cada modelo é treinado do zero em cada fold).
- **Pré-processamento quimiométrico:** correção de linha de base e tratamento espectral com `pybaselines`, `chemotools` e `kneed`.
- **Comparação entre paradigmas:**
  - **ML clássico:** `scikit-learn` e `XGBoost` (Box 5).
  - **Deep Learning / CNNs 2D:** representação bidimensional de espectros (`pyts`, `PyWavelets`) e treinamento em `PyTorch` / `torchvision` com semente única por fold (Box 6).
  - **Ensemble:** combinação de modelos no notebook `06_ensamble.ipynb`.
- **Rastreabilidade experimental:** decisões metodológicas, histórico de alterações e planilhas de resultados versionados no repositório.

---

## Estrutura do Repositório

| Arquivo / Diretório | Descrição |
| :--- | :--- |
| `00.ipynb` – `06.ipynb` | Pipeline sequencial de notebooks: ambiente, leitura dos dados, pré-processamento espectral, divisão em folds, ML clássico (Box 5) e CNNs (Box 6). |
| `06_ensamble.ipynb` | Notebook de ensemble combinando predições dos modelos avaliados. |
| `alteracoes_itu.md` | Registro detalhado das mudanças entre a versão `ITU v1` e a nova versão (`10-fold CV`, espectro completo e semente única nas CNNs). |
| `registro_decisoes.json` | Log estruturado de decisões metodológicas do experimento. |
| `changelog_itu_v2.xlsx` | Histórico de alterações e versões dos experimentos. |
| `experimentos_urina_ITU_4.xlsx` | Planilha consolidada de acompanhamento dos experimentos. |
| `dataOut26.xlsx` | Planilha de dados de entrada utilizada pelo pipeline. |
| `cache/` | Cache intermediário de execução dos notebooks *(não misturar caches entre v1 e v2/v3)*. |
| `imagens_box6/` | Figuras e representações 2D geradas para os experimentos com CNNs. |
| `apresentação.pptx` | Material de apresentação dos resultados. |
| `requirements.txt` | Dependências mínimas do ambiente Python. |

---

## Instalação do Ambiente

### 1. Criar ambiente virtual e instalar dependências

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS

pip install -r requirements.txt
```

### 2. Suporte a GPU (opcional — CUDA 12.1 para PyTorch / Box 6)

Conforme documentado em `requirements.txt`:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

> **Nota de compatibilidade:** se `onnxruntime` estiver instalado no ambiente, atualize-o (`pip install -U onnxruntime`) para garantir compatibilidade com NumPy 2.x.

---

## Dependências Principais

- **Dados e estatística:** `numpy>=2.2.6`, `pandas>=2.2.2`, `scipy>=1.13.1`, `openpyxl>=3.1.5`, `dill>=0.4.1`
- **Visualização e notebooks:** `matplotlib>=3.9.0`, `jinja2>=3.1.3`, `tqdm>=4.66.4`, `ipywidgets>=8.1.9`, `ipykernel`
- **Quimiometria / espectros:** `pybaselines>=1.2.1`, `chemotools>=0.5.0`, `kneed>=0.9.0`
- **ML clássico:** `scikit-learn>=1.7.2`, `xgboost>=3.2.0`
- **Deep Learning e transformadas 2D:** `torch>=2.5.1`, `torchvision>=0.20.1`, `pyts>=0.13.0`, `PyWavelets>=1.8.0`

---

## Cuidados de Reprodutibilidade

- Ao criar uma nova cópia/variação experimental, **não reutilize a pasta `cache/`** de uma versão anterior, pois o cache do Box 5 valida parâmetros, IDs e folds, mas não diferencia qual recorte espectral entrou.
- Consulte `alteracoes_itu.md` e `registro_decisoes.json` antes de comparar métricas entre versões.
