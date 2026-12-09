# **ITU v1 → nova versão: alterações nos notebooks**

**Objetivo:** refazer todos os experimentos com três mudanças em relação à versão atual (ITU\\v1):

* **Validação cruzada com 10 folds**, no lugar de 5 (estratificada por classe × glicosúria, como já é hoje).

* **Espectro inteiro** (650–4000 cm⁻¹, 1798 pontos), no lugar da região fingerprint (1800–900 cm⁻¹, 483 pontos).

* **Uma única semente** nas CNNs do Box 6, no lugar de 3\.

A validação cruzada continua no **modo clássico**, que já está implementado: em cada variante e configuração, o modelo é treinado do zero em cada um dos folds. No Box 6, cada fold treina com 100% do seu treino, sem reserva para parada antecipada (DA-34). Isso não muda; só o número de folds.

# **1\. Antes de começar**

* Copie a pasta ITU\\v1 para uma pasta nova (por exemplo ITU\\v2), **sem a subpasta** cache/. Leve os notebooks 00 a 06, o dataOut26.xlsx e o registro\_decisoes.json.

* Motivo: o cache do Box 5 só confere parâmetros, IDs e folds, não qual espectro entrou. Além disso, rodar na v1 sobrescreveria o box4\_divisao.pkl e os estados salvos da versão atual.

* Todas as alterações abaixo são feitas na cópia.

# **2\. Notebooks 00 e 01: nada a alterar**

O 01 já trabalha com o espectro completo (as 1798 colunas wn\_\*).

# **3\. Notebook 02: tirar a fingerprint**

## **3.1 Seção 2.1 (célula do truncamento)**

Esta é a mudança principal. Trocar:

WN\_MIN, WN\_MAX \= 900, 1800  \# limites da região fingerprint (cm⁻¹), como no tutorial

por:

WN\_MIN, WN\_MAX \= wn.min(), wn.max()  \# espectro inteiro (650–4000 cm⁻¹, 1798 pontos)

Com isso, a máscara faixa fica toda verdadeira, e mat\_fp, wn\_fp, cols\_fp e df\_fp passam a conter o espectro inteiro. Os nomes continuam com "fp" de propósito: todo o código seguinte (02 a 06\) usa essas variáveis, então nada quebra. **Não renomeie as variáveis.**

Ainda na seção 2.1:

* A figura de zoom (retângulo \+ funil do espectro completo para a fingerprint) perde o sentido. Apagar a parte do retângulo e do funil, ou a figura inteira, deixando só o gráfico dos espectros.

* Reescrever o markdown da 2.1, que justifica o corte em 1800–900 cm⁻¹.

## **3.2 Etapas que se reajustam sozinhas (só rodar e conferir)**

* **2.3, janela do Savitzky-Golay:** o cotovelo é recalculado. O espaçamento continua ≈1,86 cm⁻¹, então a janela deve continuar 9\. Atualizar a justificativa, que cita "483 pontos".

* **2.4–2.5, airPLS:** a busca de λ roda de novo. A região sem bandas SEM\_BANDA \= (1760, 1800\) continua existindo no espectro inteiro. Mas o λ escolhido pode mudar por causa da banda larga de O–H: anotar o valor novo e atualizar os textos que citam λ \= 10⁶.

* **2.9, 2ª derivada:** a janela 21 é fixa e continua valendo.

* Revisar os markdowns que citam 483 pontos ou a faixa 1800–900 cm⁻¹.

# **4\. Notebook 03: só textos**

Nada no código. Atenção: a segunda checagem de outliers (3.4) roda nas três variantes. Com o espectro inteiro, **o conjunto removido pode mudar**, e as "1750 amostras finais" podem virar outro número. Revisar, no 03 e nos seguintes, os textos que citam 1750, 1400 e 350\.

# **5\. Notebook 04: 10 folds**

Seção 4.1, trocar:

K \= 5  \# número de folds da validação cruzada no treino (ver DA-17)

por:

K \= 10  \# número de folds da validação cruzada no treino (ver DA-17)

O StratifiedKFold, o vetor folds, a lista FOLDS e o arquivo box4\_divisao.pkl já usam K. No markdown da 4.1, trocar "5-fold" e "5 partes de 280" por "10-fold" e "10 partes de ≈140". Cada rodada passa a ter ≈1260 amostras de treino e ≈140 de validação.

# **6\. Notebook 05: títulos e textos**

O código já percorre FOLDS e usa K (por exemplo, np.zeros((K, len(REGIOES))) na 5.10). O γ do SVM usa n\_var, lido da matriz, então se ajusta sozinho às 1798 variáveis. O que está fixo no código:

| Seção | O que trocar |
| :---- | :---- |
| 5.1 | título "... validação cruzada 5-fold no treino ..." → f"... validação cruzada {K}-fold no treino ..." |
| 5.2, 5.3, 5.4, 5.5, 5.6 | títulos das tabelas com "validação cruzada 5-fold" → f"validação cruzada {K}-fold" |
| 5.4 | título com "p \= 483 variáveis" → f"p \= {n\_var} variáveis" (hoje n\_var é local da função svm\_rbf; calcular fora dela, ex.: n\_var \= VARIANTES\_B3\[next(iter(VARIANTES\_B3))\].shape\[1\]) |
| 5.8 | rótulo "(média dos 5 folds)" → f"(média dos {K} folds)" |
| 5.10 | rótulos "média dos 5 folds" e "VIP médio dos 5 folds" → {K} |
| 5.10 | BANDAS\_REF só tem bandas de 930 a 1675 cm⁻¹. As regiões novas (650–900 e 1800–4000) vão aparecer como "sem atribuição". Se alguma delas entrar no top 8, acrescentar bandas da literatura (ex.: O–H/N–H ≈3300, C–H ≈2950), com referência. |
| markdowns | "5 folds" → "10 folds"; "1120 / 280" → "≈1260 / ≈140"; "483" → "1798"; valores de AUC e conclusões precisam ser reescritos depois de rodar |

# **7\. Notebook 06: uma semente**

Seção 6.3.1 (config), trocar:

SEMENTES \= \[0, 1, 2\]  \# 3 treinos por fold; o escore de cada amostra é a média dos 3 (DA-36)

por:

SEMENTES \= \[0\]  \# 1 treino por fold (DA-36)

O treino, o escore fora-do-fold e o teste final já fazem a média sobre SEMENTES, então funcionam com uma só. O que quebra ou perde o sentido:

| Onde | O que fazer |
| :---- | :---- |
| 6.4.1, 6.4.2, 6.5, 6.6, 6.6.2 | Remover os cartões e colunas "desvio entre sementes". Eles usam groupby('fold')\['AUC da semente'\].std(), que vira nan com uma semente. |
| 6.3.6, grafico\_cv | O painel da direita ("variação entre sementes") fica redundante: remover o painel ou deixar só o da esquerda. |
| 6.3.6, 6.5, 6.6, 6.6.1, 6.6.2 | Rótulos fixos "média dos 5 folds" e "AUC (média ± desvio nos 5 folds)" → usar {K}. |
| 6.6 | título do diagnóstico "tempo dos 15 treinos" → 10 treinos. |
| 6.3.1 | Tabela Chagas × ITU: atualizar as linhas "divisão" (80/20 \+ 10 folds), "treino" (média nos 10 folds) e "sementes" (1). |
| markdowns | "2 variantes × 5 folds × 3 sementes", "180 treinos", "60 treinos", "≈1120 amostras", "483 pontos", "≈4 cm⁻¹ por pixel" e os parágrafos de resultado. |

As imagens (6.2) e a ResNet1D já usam N\_PONTOS, que lê o tamanho da matriz. Os checkpoints em cache/box6\_treinos/ são identificados por uma assinatura que inclui os folds, então os treinos antigos não são reaproveitados por engano.

# **8\. registro\_decisoes.json**

| Decisão | Nova escolha |
| :---- | :---- |
| DA-05 · região espectral | Espectro inteiro, 650–4000 cm⁻¹ (1798 pontos) |
| DA-17 · número de folds | k \= 10, estratificado por classe × glicosúria |
| DA-36 · sementes das CNNs | 1 semente por fold |
| DA-38 · origem das imagens | 1798 → 224 pontos por PAA (≈15 cm⁻¹ por pixel) |
| DA-40 · divisão nas CNNs | Mesma divisão do Box 4, com 10 folds |
| DA-06, DA-07, DA-31 | Conferir depois de rodar: janela do SG, λ do airPLS e número de regiões podem mudar |

# **9\. Ordem de execução**

Rodar **02 → 03 → 04 → 05 → 06**, cada um até o fim (incluindo a célula de salvar\_estado), porque cada notebook carrega o estado salvo pelo anterior. Salvar o notebook (Ctrl+S) antes de rodar o seguinte, senão aparece o aviso de estado desatualizado.

# **10\. Pontos de atenção**

* **Imagens das CNNs 2D:** hoje a PAA reduz 483 pontos para 224 (≈4 cm⁻¹ por pixel). Com 1798 pontos, cada pixel passa a cobrir ≈15 cm⁻¹. Os vales estreitos da variante B vão ser achatados.

* **Positivas por fold:** com 10 folds, cada validação tem só \~18 Positivas (antes \~36). O desvio entre folds tende a aumentar, sobretudo no ponto de sensibilidade 95%.

* **Regiões sem interesse químico:** o espectro inteiro traz a faixa do CO₂ (\~2400–2300 cm⁻¹) e a borda ruidosa do ATR (650–900 cm⁻¹). Se aparecerem como importantes na 5.10, registrar e avisar.

* **Tempo de execução:** o Box 5 fica mais lento (o dobro de folds e \~3,7× mais variáveis). A permutação da 5.8, que levava \~1 h no SVM, deve passar de 2 h. No Box 6 o número de treinos cai para 2/3 (10 em vez de 15 por configuração), mas a ResNet1D fica mais lenta com entrada de 1798 pontos.