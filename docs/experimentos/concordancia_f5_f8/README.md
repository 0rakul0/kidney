# Concordância e incerteza cortical · F5 e F8

A concordância cortical é inferior à da medula e do complexo ecogênico central (CEC). Quatro pares de polígonos idênticos elevam a estimativa de concordância humana. A F5 recuperou mais córtex e a F8 teve maior precisão. A diferença de IoU entre os modelos é pequena e incerta. A cobertura da cápsula prevista tem uma associação mais consistente com a IoU cortical do que os indicadores de qualidade visual avaliados.

## Comparação principal

Validação em resolução nativa, com 50 imagens de 40 exames e três sementes por modelo (42, 123, 2026). A F5 corresponde à repetição com o mesmo protocolo da F8. Usamos seis checkpoints selecionados pela IoU média das estruturas frente a A1. Recalculamos 300 previsões e exigimos igualdade pixel a pixel com as máscaras arquivadas. Nenhuma imagem do teste foi avaliada. Uma imagem sem anotação de CEC por A2 tem córtex e medula válidos. Mantivemos esse caso na análise cortical. O recorte com todas as estruturas contém 49 imagens de 39 exames.

| Córtex · 50 imagens | Dice (%) | IoU (%) | IC 95% da IoU (%) | F1 do contorno (%) |
|---|---:|---:|---:|---:|
| A1 × A2 | 61,28 | 46,96 | 39,86 a 54,29 | 32,13 |
| F5 × A1 | 60,87 | 45,34 | 41,42 a 49,16 | 27,29 |
| F5 × A2 | 55,52 | 40,26 | 35,94 a 44,35 | 25,84 |
| F8 × A1 | 60,04 | 44,64 | 40,66 a 48,77 | 26,29 |
| F8 × A2 | 54,74 | 39,82 | 35,34 a 44,42 | 25,02 |
| F5 × votos probabilísticos | 57,96 | 42,10 | 38,57 a 45,46 | — |
| F8 × votos probabilísticos | 57,10 | 41,46 | 37,78 a 45,30 | — |

A diferença F8 menos F5 frente aos votos foi de −0,64 ponto percentual (IC 95% de −1,95 a +0,64). Ao excluir um exame por vez, a diferença permaneceu entre −0,87 e −0,04 ponto. A precisão contra os votos foi de 61,51% na F5 e 63,35% na F8. A sensibilidade foi de 59,65% e 56,81%, respectivamente. A diferença entre a IoU contra A1 e contra A2 foi de +5,08 pontos na F5 e +4,82 na F8. A seleção de pesos favoreceu A1 por desenho. Não há referência independente para decidir qual anotador representa melhor a anatomia.

### Sensibilidade à identidade de polígonos

Os arquivos reviewed_labels_1.csv e reviewed_labels_2.csv têm exatamente os mesmos atributos de região e polígonos em V31, V43, V47 e V50. As máscaras finais também coincidem. A origem dessa coincidência é desconhecida. Preservamos os dados e não pressupomos independência nesses casos.

| Amostra | IoU A1 × A2 | F5 × leitores | F8 × leitores | F5 × votos | F8 × votos |
|---|---:|---:|---:|---:|---:|
| Todas as 50 | 46,96% | 42,80% | 42,23% | 42,10% | 41,46% |
| 46 com polígonos diferentes | 42,35% | 42,99% | 42,28% | 42,22% | 41,45% |

A coluna de leitores calcula a média das IoUs contra A1 e A2 separadamente. A coluna de votos usa a interseção e a união fracionárias da máscara discreta com a média dos votos. Em 46 imagens de 38 exames, a diferença entre a média contra os leitores e a concordância humana foi +0,64 ponto na F5 (IC 95% de −4,86 a +5,82) e −0,07 na F8 (−6,93 a +6,13). A proximidade não demonstra equivalência nem um limite máximo de desempenho. A IoU entre as máscaras corticais brutas foi de 46,97% nas 50 imagens, próxima da estimativa multiclasse de 46,96%.

### Recorte compatível com a série anterior

| Estrutura · 49 imagens | Dice A1 × A2 | IoU A1 × A2 | IoU F5 × votos | IoU F8 × votos |
|---|---:|---:|---:|---:|
| Córtex | 61,09% | 46,80% | 42,39% | 41,88% |
| Medula | 69,35% | 56,25% | 52,99% | 53,09% |
| CEC | 84,03% | 73,54% | 68,98% | 69,60% |

## Onde há discordância

Dentro da união das cápsulas humanas, a discordância binária sobre o córtex ocupa em média 9,86% da área por imagem. Dos 424.325 pixels em que apenas um anotador marcou córtex, 56,69% ficaram dentro da outra cápsula sem uma das três classes internas, 23,61% ficaram fora da outra cápsula, 19,45% receberam medula e 0,25% receberam CEC. São frações do total de pixels. O CSV também contém a média por imagem, que atribui menos peso aos rins grandes. A ausência de uma classe interna pode refletir o critério de desenho. Ela não comprova uma anotação incorreta.

Nas 46 imagens com discordância, 50,90% dos pixels disputados ficaram, em média, na faixa de dilatação de dois pixels ao redor do contorno interno de A1 ou A2. Entre pixels de acordo na união das cápsulas, o erro binário médio das três sementes foi de 29,15% nessa faixa e 4,10% fora dela na F5. Na F8, 29,93% e 3,86%.

| Medida espacial | F5 | F8 |
|---|---:|---:|
| Entropia média nos pixels disputados, 46 imagens | 0,405 bit | 0,363 bit |
| Entropia média no acordo, mesmas 46 | 0,134 bit | 0,112 bit |
| AUC da entropia para localizar discordância, 46 | 0,717 | 0,721 |
| AUC para localizar erro da maioria no acordo, 50 | 0,826 | 0,829 |
| Erro binário médio nas regiões de acordo, 50 | 5,85% | 5,72% |
| Córtex comum aos dois leitores perdido pelo modelo | 25,68% | 28,36% |
| Erros em acordo cobertos pelos 20% mais incertos da cápsula prevista | 74,48% | 75,74% |

A entropia binária é calculada sobre a probabilidade cortical média das três sementes. A divergência de Jensen–Shannon é a entropia da média menos a média das entropias. Os mapas medem incerteza preditiva, sem garantia de calibração. A AUC é calculada por imagem com empates por postos médios. Um erro da maioria requer erro em pelo menos duas sementes. O erro médio contabiliza a fração das sementes que erraram em cada pixel.

Para triagem, ordenamos apenas os pixels da cápsula prevista pela entropia, sem consultar A1/A2 para selecioná-los. Empates no limiar recebem peso fracionário. Os 20% mais incertos cobriram 74,48% dos erros da F5 (IC 95% de 69,39 a 79,68) e 75,74% da F8 (70,17 a 81,34) em áreas de acordo. Capturaram 52,22% e 53,60% da discordância humana nas 46 imagens. A métrica top20_error_share no CSV espacial usa apenas regiões de acordo para selecionar pixels e constitui uma análise retrospectiva distinta. Para uso na curadoria, consultar triagem_resumo.csv.

## Qualidade de imagem e cobertura

Não encontramos uma classificação independente de qualidade visual por exame nesta amostra. Calculamos indicadores contínuos no ultrassom original, antes do CLAHE. Usamos o interior da união das cápsulas humanas com erosão 5×5 para contraste, gradiente e resíduo. CNR e visibilidade da interface dependem das anotações. Nenhum indicador é uma avaliação clínica de qualidade.

| Correlação de Spearman | IoU A1 × A2 | IoU F5 × votos | IoU F8 × votos |
|---|---:|---:|---:|
| Contraste P95 − P5 | −0,217 | −0,272 | −0,272 |
| Gradiente médio após suavização | 0,145 | −0,014 | −0,095 |
| Resíduo absoluto de alta frequência | −0,044 | 0,022 | −0,074 |
| Contraste córtex–medula relativo à dispersão (CNR) | 0,030 | 0,014 | −0,059 |
| Gradiente na interface córtex–medula | 0,145 | −0,135 | −0,248 |
| Cobertura da cápsula prevista | 0,106 | 0,425 | 0,466 |
| Concordância cortical humana | — | 0,438 | 0,388 |

Os intervalos das associações com os cinco indicadores visuais incluem zero. Não se pode concluir que a qualidade seja irrelevante. O resíduo combina textura, speckle e ruído. A interface foi mensurável nas duas anotações de 49 casos. V12 ficou fora dessa correlação. O gradiente usa Sobel após suavização gaussiana de sigma 1. O CNR usa a diferença absoluta das médias de intensidade dividida pela raiz da soma das variâncias, com média entre leitores.

A cobertura é a fração da união das cápsulas humanas contida na previsão de cápsula. A correlação com a IoU contra os votos foi 0,425 (0,169 a 0,654) na F5 e 0,466 (0,227 a 0,681) na F8. Após controle por área renal em pixels, as correlações parciais foram 0,421 e 0,473. Sem os quatro pares idênticos, foram 0,411 e 0,455 antes do ajuste. No terço de menor cobertura, as IoUs foram 37,6% e 36,1%. No de maior cobertura, 47,7% e 48,3%. A cobertura é uma propriedade da etapa de segmentação e depende das máscaras humanas para ser medida.

Em média, 9,82% do córtex comum ficou fora da cápsula prevista. Nessa região o pipeline força fundo e a entropia é zero. Uma estratégia baseada apenas em incerteza perde essas falhas. A concordância dos leitores e as métricas dos modelos compartilham referências, portanto suas correlações não permitem inferir causalidade.

## Revisão recomendada

1. Conferir a origem dos quatro pares idênticos antes de usar a concordância como referência no artigo. Manter as duas análises.
2. Revisar V07, V30 e V22 para cobertura insuficiente da cápsula. Revisar V12 pela baixa concordância e pela interface mal definida nas máscaras. Conferir a definição de fundo interno e a fronteira córtex–medula com os anotadores.
3. Usar os mapas de entropia para priorizar regiões de revisão manual e incluir uma inspeção separada da cápsula. Antes de alterar os modelos, comparar a cápsula prevista com recortes de cápsula manual em um experimento controlado. Se possível, obter classificação visual cega de qualidade.

## Estatística e arquivos

As estimativas usam a média das métricas das três sementes por imagem antes da agregação. Os intervalos percentis de 95% usam dez mil reamostragens pareadas por exame para médias e cinco mil para Spearman, com postos recalculados. As sementes não contam como exames adicionais. Análises exploratórias sem correção por multiplicidade, condicionadas aos pesos selecionados. Campos vazios indicam medidas indefinidas. Todas as proporções nos CSVs estão em frações.

- atlas.html funciona localmente e contém os 50 casos. revisao.csv relaciona os códigos V01–V50 aos arquivos, em ordem de erro conjunto nas regiões de acordo. Os mapas de erro mostram a quantidade de sementes em desacordo com ambos os anotadores. Os arquivos incluem dados por exame e devem permanecer sob controle de acesso.
- comparacoes.csv contém 2.831 comparações individuais. concordancia.csv, contrastes_cortex.csv, comparacoes_imagem.csv e confusao.csv permitem separar estrutura, modelo, anotador e semente. sensibilidade.csv, auditoria_fontes.csv e influencia_exames.csv registram as verificações de robustez.
- espacial.csv, discordancias.csv, triagem.csv e resumos contêm as métricas espaciais. imagens.csv, associacoes.csv, associacoes_distintas.csv e tercis.csv guardam os indicadores de qualidade. Os mapas NPZ têm resolução original. Os NPY de probabilidade por semente usam recortes nativos localizados por probabilidades.csv. As chaves error dos NPZ contam sementes erradas em acordo e js mede divergência em bits.
- Para reproduzir na raiz do projeto com a .venv e os dados locais, executar com Python -m os módulos de src.segmentation.experiments nesta ordem: export_cortex_probabilities, cortex_agreement, summarize_cortex_agreement, cortex_sensitivity e cortex_review. A referência multiclasse recorta cada estrutura pela cápsula do leitor e dá prioridade ao CEC, seguido pela medula e pelo córtex nos pixels sobrepostos.
