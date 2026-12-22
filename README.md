# Classificação de ITU via Espectroscopia FTIR e Machine Learning (v3)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2%2B-EB5B26)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7%2B-F7931E?logo=scikitlearn&logoColor=white)

Pesquisa aplicada em **Ciência de Dados, Quimiometria e Deep Learning** para detecção de **Infecção do Trato Urinário (ITU)** a partir de espectros **FTIR de urina** (`650–4000 cm⁻¹`, 1798 pontos), comparando modelos clássicos (**SVM RBF, PLS-DA, PCA-LDA, XGBoost**) e redes neurais convolucionais (**ResNet1D e ResNet50 2D** com representações **CWT, GAF e MTF**) sob validação cruzada estratificada de **10 folds** e testes estatísticos pareados.

## Sumário

- [Contexto e problema](#contexto-e-problema)
- [Arquitetura do pipeline experimental](#arquitetura-do-pipeline-experimental)
- [Principais decisões metodológicas](#principais-decisões-metodológicas)
- [Resultados obtidos](#resultados-obtidos)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Tecnologias e bibliotecas](#tecnologias-e-bibliotecas)
- [Como rodar localmente](#como-rodar-localmente)
- [Possíveis melhorias futuras](#possíveis-melhorias-futuras)
- [Privacidade e dados clínicos](#privacidade-e-dados-clínicos)
- [Licença](#licença)

---

## Contexto e problema

O diagnóstico padrão de ITU (urocultura) pode levar dias para retornar resultado definitivo. A espectroscopia infravermelha por transformada de Fourier (**FTIR**) aplicada a amostras de urina permite triagem rápida e não invasiva, gerando sinais de alta dimensionalidade (`1798` pontos por espectro).

O desafio central deste projeto foi avaliar, com **rigor estatístico e zero *data leakage***, se redes neurais convolucionais profundas (CNNs 1D e 2D sobre transformadas espectro-imagem) realmente superam modelos quimiométricos/tabulares clássicos quando o conjunto de teste tem centenas de amostras desbalanceadas (`350` amostras, `46` positivas no teste).

---

## Arquitetura do pipeline experimental

```mermaid
flowchart LR
    A["00.ipynb – 01.ipynb\nAmbiente e leitura\ndos espectros (650–4000 cm⁻¹)"] --> B["02.ipynb\nPré-processamento quimiométrico\n(pybaselines, chemotools)"]
    B --> C["03.ipynb – 04.ipynb\nAnálise exploratória e divisão\nestratificada (10-fold CV)"]
    C --> D["05.ipynb (Box 5)\nML Clássico:\nPCA-LDA, PLS-DA, SVM RBF, XGBoost"]
    C --> E["06.ipynb (Box 6)\nDeep Learning (PyTorch):\nResNet1D e ResNet50 2D\n(CWT, GAF, MTF)"]
    D --> F["06_ensamble.ipynb\nEnsembles e comparação\npareada no teste"]
    E --> F
    F --> G["DeLong + Bootstrap (2000×)\n+ Correção de Holm"]
```

---

## Principais decisões metodológicas

As **49 decisões experimentais (`DA-01` a `DA-49`)** estão rastreadas em [`registro_decisoes.json`](registro_decisoes.json). Entre os destaques:

- **Espectro completo (`650–4000 cm⁻¹`, 1798 pontos):** evolução da v1 (restrita à região *fingerprint* `900–1800 cm⁻¹`, 483 pontos) para o espectro inteiro na v2/v3, conforme detalhado em [`alteracoes_itu.md`](alteracoes_itu.md).
- **Validação cruzada estratificada (`10-fold CV`):** estratificação conjunta por **classe × glicosúria**, com treinamento do zero em cada fold (*modo clássico*), evitando vazamento entre subgrupos clínicos.
- **Avaliação estatística pareada no conjunto de teste:** uso combinado de **bootstrap pareado (2000 reamostragens)** e **teste de DeLong** para AUCs correlacionadas, com **correção de Holm** para múltiplas comparações — evitando falsos positivos ao comparar 4 finalistas CNN contra 2 clássicos (8 pares).
- **Investigação de ablação em CNNs 2D (1, 2 e 3 canais):** separação experimental entre `GAF + MTF` (eixos alinhados) e `CWT + GAF` (desalinhados), mostrando que a queda de desempenho dos 3 canais foi causada pela **MTF**, e não pelo desalinhamento entre eixos.
- **Proteção de dados e artefatos:** todas as planilhas (`.xlsx`), caches (`.pkl`), apresentações (`.pptx`) e arquivos de IDE foram **removidos de todo o histórico Git** e bloqueados no `.gitignore`.

---

## Resultados obtidos

Métricas registradas em [`registro_decisoes.json`](registro_decisoes.json) no conjunto de teste independente (**350 amostras, 46 positivas**):

| Versão | Escopo espectral / CV | Melhor modelo clássico | Melhor CNN / Ensemble | Comparação pareada (Holm) |
| :--- | :--- | :--- | :--- | :--- |
| **v1** | *Fingerprint* (`900–1800 cm⁻¹`), 5-fold CV | **SVM RBF · B — AUC `0,815`** | ResNet50 · CWT · B — AUC `0,727` | 3 de 4 CNNs significativamente abaixo do SVM RBF (`p < 0,05`); contra PLS-DA · B + vetorial, sem diferença significativa (`p = 0,216–0,773`). |
| **v2 / v3** | Espectro inteiro (`650–4000 cm⁻¹`), 10-fold CV | **PCA-LDA · B / + vetorial — AUC `0,766–0,767`** | ResNet50 · ensemble CWT + GAF · B — AUC `0,750` | Nenhuma das 8 comparações contra PCA-LDA foi estatisticamente significativa após Holm (`p = 0,360–1,000`). |

> **Conclusão prática:** neste regime de dados espectrais clínicos, **modelos clássicos bem pré-processados (SVM RBF / PCA-LDA / PLS-DA)** mantiveram desempenho competitivo ou superior às ResNets 2D com custo computacional muito menor — reforçando a importância de *baselines* sólidos antes de escalar para Deep Learning.

---

## Estrutura do repositório

| Arquivo / Diretório | Descrição |
| :--- | :--- |
| `00.ipynb` – `06.ipynb` | Pipeline sequencial completo (ambiente, leitura, quimiometria, divisão estratificada, Box 5 ML clássico e Box 6 CNNs). |
| `06_ensamble.ipynb` | Combinação de modelos (*ensembles*) e avaliação comparativa. |
| `registro_decisoes.json` | Registro estruturado das 49 decisões metodológicas e resultados (`DA-01`–`DA-49`). |
| `alteracoes_itu.md` | Documentação técnica das mudanças entre `ITU v1` e `ITU v2/v3`. |
| `imagens_box6/` | Exemplos visuais das representações espectrais 2D (`CWT`, `GAF`, `MTF`) para as variantes A e B. |
| `requirements.txt` | Dependências Python mínimas com versões base. |
| `.gitignore` | Bloqueio total de planilhas, caches, pesos de modelo, apresentações e arquivos de IDE. |

---

## Tecnologias e bibliotecas

- **Dados e estatística:** `numpy>=2.2.6`, `pandas>=2.2.2`, `scipy>=1.13.1`, `openpyxl>=3.1.5`, `dill>=0.4.1`
- **Quimiometria / espectros:** `pybaselines>=1.2.1`, `chemotools>=0.5.0`, `kneed>=0.9.0`
- **ML clássico:** `scikit-learn>=1.7.2`, `xgboost>=3.2.0`
- **Deep Learning e transformadas 2D:** `torch>=2.5.1`, `torchvision>=0.20.1`, `pyts>=0.13.0`, `PyWavelets>=1.8.0`
- **Visualização e notebooks:** `matplotlib>=3.9.0`, `jinja2>=3.1.3`, `tqdm>=4.66.4`, `ipywidgets>=8.1.9`, `ipykernel`

---

## Como rodar localmente

### Pré-requisitos
- **Python 3.10+** (GPU CUDA 12.1 opcional para treinar as CNNs do Box 6).
- **Variáveis de ambiente:** não utiliza `.env` nem chaves de API.
- **Dados de entrada:** as planilhas originais não estão incluídas no repositório (veja seção de privacidade). Para reproduzir localmente, posicione sua própria planilha espectral compatível na raiz do projeto.

### Instalação

```bash
git clone https://github.com/raonytog/spectroscopy-v3.git
cd spectroscopy-v3

python3 -m venv venv
source venv/bin/activate  # Linux/macOS

pip install -r requirements.txt

# Opcional: PyTorch com CUDA 12.1 (Box 6)
# pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

> **Reprodutibilidade:** ao criar variações experimentais em cópia, nunca reutilize a pasta `cache/` de outra versão experimental.

---

## Possíveis melhorias futuras

- Empacotar as rotinas de pré-processamento espectral (`pybaselines`/`chemotools`) e avaliação pareada (DeLong/bootstrap) em módulos Python reutilizáveis em `src/`.
- Avaliar calibração de probabilidades (ex.: Platt scaling / isotônica) e curvas de decisão clínica.
- Integrar rastreamento de experimentos com **MLflow** para substituir planilhas manuais de acompanhamento.

---

## Privacidade e dados clínicos

Por questões de **ética em pesquisa e LGPD**, todas as planilhas (`.xlsx`), caches intermediários (`.pkl`) e apresentações (`.pptx`) foram **removidos de todo o histórico do repositório** antes da publicação. Apenas o código, os notebooks, as imagens ilustrativas das transformadas e o registro metodológico das decisões foram mantidos.

---

## Licença

Repositório publicado para portfólio acadêmico e científico. Ainda não possui arquivo `LICENSE` formal.
