# G6h.3b — Resultados analisados em 24/12/2026

## Conclusão e decisão

A expansão probabilística da cápsula melhora modestamente o Dice cortical
contra A2, mas não demonstra ganho de Dice contra A1 e reduz a precisão
conhecida contra A1. Os efeitos nos descritores são pequenos e heterogêneos.
**Os resultados não sustentam substituir `native04` por uma nova cápsula como
padrão.** `prob_035` e `prob_030` permanecem candidatas exploratórias;
`band_only` permanece como controle geométrico. [S2–S4]

O problema principal passa a ser explicar onde ocorrem os ganhos e as
regressões. A rede modifica também os rótulos dentro da cápsula original,
enquanto grande parte da faixa nova recebe rótulo 0. Isso fundamenta a
[auditoria espacial G6h.3c](G6h3c.md), usando predições já salvas. Não é uma
ablação causal dos componentes da rede nem um resultado clínico sobre
fibrose. [S4–S5]

## Rodada e evidência de execução

A rodada recebida foi `20261224T153334Z_098e8256`, iniciada às **12:33:34 de
24/12/2026, horário de São Paulo**. O relatório registra modo `collect` e
estado `verified`. Os **23,776 segundos** correspondem à verificação/coleta,
não ao tempo de inferência de todas as imagens. O log declara que nenhuma
nova inferência CUDA foi executada nessa chamada. [S1]

O resultado informado está em `G:\kidney\results\family_g_14`; o diagnóstico,
em `G:\kidney\results\capsule_propagation_validation\20261224T153334Z_098e8256`.
Essa é a unidade registrada nos arquivos recebidos, embora etapas anteriores
tenham sido executadas ou documentadas em `D:`. [S1]

| Verificação dos arquivos recebidos | Resultado |
| --- | --- |
| ZIP versus hash do relatório externo | Coincide. |
| Conteúdo do ZIP | 15 arquivos de conteúdo e um manifesto: 16 membros. |
| Hashes e tamanhos do manifesto | Os 15 arquivos conferem. |
| Protocolos G6h.3a e H4a.1 | Iguais, byte a byte, aos do pacote anterior. |
| Replay de máscaras `native04` | 600/600 comparações exatas registradas. |
| Replay de perfis automáticos `native04` | 600/600 comparações registradas como válidas. |
| Combinações modelo interno × seed no replay | 12 linhas de 50 imagens cada. |
| Deltas de sobreposição | 2.048 contrastes compatíveis com as médias. |
| Deltas de mudanças espaciais | 704 contrastes compatíveis com as médias. |
| Deltas de MAE | 656 contrastes compatíveis com as médias. |

O `preflight` sem inspeção de ambiente/CUDA é esperado no modo de coleta.
O produtor exige também o replay dos 99 perfis manuais antes de finalizar,
mas a tabela individual dessa verificação não está no ZIP. Nesta análise
foram conferidos integridade, agregados e consistência aritmética; não houve
nova execução da rede, reconstrução de máscaras ou recomputação dos perfis
diretamente dos pixels. [S1, S5, C1]

## Desenho e unidades

São quatro modelos internos (`G3b`, `G6g_none`, `G6g_mean`,
`G6g_individual`), quatro cápsulas e três seeds (42, 123 e 2026). As 2.400
avaliações automáticas planejadas não representam 2.400 exames independentes.
A1 contém **50 imagens/40 exames**; A2, **49 imagens/39 exames**. Os modelos
permanecem congelados. [S5]

A inferência usa a cápsula candidata no recorte, nos guias, no contexto e no
suporte da predição. As medidas usam tons de cinza originais e a geometria de
`native04` fixa para setores e `near_05`. As médias dão peso igual aos exames
depois da combinação de imagens e seeds. Nos descritores, os erros absolutos
precedem a combinação de leitores e seeds, e cada campo usa a interseção dos
casos válidos em todos os braços e leitores. [S3, S5, C1–C2]

Os intervalos são de bootstrap por exame com 10.000 reamostragens,
exploratórios e sem ajuste por multiplicidade. Deltas de Dice, recall e
precisão aparecem em pontos percentuais. Deltas de MAE mantêm a unidade do
erro, com valores negativos favoráveis à candidata. Não há contraste pareado
entre modelos internos diferentes neste painel. [S2–S5]

## Segmentação cortical

![Contrastes de Dice e precisão conhecida](figuras/G6h3b_dice_precisao_20261224.png)

### Dice global

Dice do controle em porcentagem; deltas e IC95% em pontos percentuais.
Cada comparação usa `native04` do mesmo modelo interno. [S2]

| Modelo | Leitor | Dice native04 | Δ prob_035 [IC95%] | Δ prob_030 [IC95%] | Δ band_only [IC95%] |
| --- | --- | --- | --- | --- | --- |
| G3b | A1 | 60,920 | −0,042 [−0,321; 0,230] | −0,036 [−0,439; 0,363] | −6,194 [−8,477; −3,977] |
| G6g_none | A1 | 60,995 | −0,044 [−0,343; 0,247] | −0,066 [−0,512; 0,356] | −4,949 [−6,963; −2,916] |
| G6g_mean | A1 | 61,131 | −0,029 [−0,321; 0,258] | −0,106 [−0,549; 0,307] | −4,807 [−6,764; −2,822] |
| G6g_individual | A1 | 61,138 | −0,048 [−0,339; 0,242] | −0,119 [−0,549; 0,286] | −4,908 [−6,845; −2,936] |
| G3b | A2 | 57,235 | +0,302 [0,093; 0,522] | +0,506 [0,210; 0,819] | −2,845 [−4,887; −0,837] |
| G6g_none | A2 | 57,350 | +0,301 [0,049; 0,565] | +0,494 [0,136; 0,871] | −1,480 [−3,412; 0,414] |
| G6g_mean | A2 | 57,395 | +0,286 [0,042; 0,542] | +0,437 [0,098; 0,789] | −1,314 [−3,174; 0,520] |
| G6g_individual | A2 | 57,526 | +0,284 [0,047; 0,535] | +0,425 [0,091; 0,775] | −1,455 [−3,316; 0,373] |

Os oito contrastes probabilísticos contra A2 têm intervalos acima de zero.
Contra A1, os oito deltas são pequenos, negativos e compatíveis com zero.
Isso não constitui um teste formal de interação entre leitores; suas coortes
não são idênticas. Os quatro modelos compartilham dados e componentes,
portanto também não representam quatro estudos independentes. [S2]

### Trade-off no G6g_individual

A variante individual é detalhada por continuidade com a investigação
anterior; não foi selecionada como vencedora nesta análise. [S2]

| Leitor | Cápsula | Δ recall, pp [IC95%] | Δ precisão conhecida, pp [IC95%] |
| --- | --- | --- | --- |
| A1 | prob_035 | +0,276 [−0,039; 0,591] | −0,493 [−0,965; −0,089] |
| A1 | prob_030 | +0,454 [0,038; 0,848] | −0,913 [−1,771; −0,230] |
| A2 | prob_035 | +0,616 [0,334; 0,918] | −0,060 [−0,420; 0,326] |
| A2 | prob_030 | +0,992 [0,583; 1,427] | −0,347 [−1,212; 0,297] |

`precision_known` exclui de seu denominador as predições em áreas internas
sem anotação. O Dice convencional conserva essas predições, por isso as duas
métricas precisam ser lidas junto da disponibilidade da referência. [S2, C2]

Na comparação direta `prob_030 − prob_035`, o Dice da variante individual
muda **−0,071 pp [−0,288; 0,133] em A1** e **+0,141 pp [−0,028; 0,307] em
A2**. Esses contrastes não distinguem os limiares em Dice. Em A1, a precisão
conhecida cai mais **0,420 pp [−0,865; −0,064]** com `.30`. [S2]

## Recuperação externa e mudanças internas

Para `G6g_individual`, os números abaixo são percentuais do **córtex manual
total**, não percentuais da faixa acrescentada nem médias de precisão. [S4]

| Leitor | Cápsula | Córtex manual disponível na faixa nova | Córtex novo correto [IC95%] | Córtex novo errado conhecido |
| --- | --- | --- | --- | --- |
| A1 | prob_035 | 0,8075% | 0,0576% [0,0297; 0,0915] | 0,1099% |
| A1 | prob_030 | 1,5285% | 0,1561% [0,0795; 0,2512] | 0,3423% |
| A1 | band_only | 5,4430% | 1,7233% [1,1984; 2,2722] | 9,6302% |
| A2 | prob_035 | 1,0367% | 0,0643% [0,0340; 0,0995] | 0,0953% |
| A2 | prob_030 | 1,9616% | 0,1826% [0,1030; 0,2738] | 0,2515% |
| A2 | band_only | 7,0373% | 2,6242% [1,9256; 3,3534] | 7,5292% |

Em `G6g_individual + prob_030`, A1, a expansão adiciona em média **1.784,96
pixels por exame**: 1.653,45 recebem rótulo 0, 66,81 córtex, 7,19 medula e
57,51 CEC. Entre os 66,81 pixels previstos como córtex, 19,03 são corretos,
2,40 pertencem a outro tecido conhecido, 35,30 estão fora da cápsula manual
e 10,08 estão em área manual desconhecida. [S4]

Na mesma comparação, **2.448,48 pixels dentro de native04 mudam de classe**;
530,97 passam a córtex e 392,62 deixam de ser córtex. Esses dois últimos
números são mudanças de rótulo, não contagens de acertos. `band_only` altera
9.362,48 pixels internos, com 1.227,34 passando a córtex e 2.388,67 deixando
essa classe. [S4]

Os agregados mostram a coexistência de recuperação externa e alterações
internas; não isolam os efeitos do recorte, dos guias ou do contexto. Não se
deve dividir médias de recuperação por médias de potencial para apresentá-las
como uma média da taxa de recuperação. [S4–S5]

## Descritores: ganhos e regressões

MAEs para `G6g_individual`. Os globais usam 49 imagens/39 exames; `near_05`
usa 47/37. O erro de razões percentuais é expresso em pontos percentuais.
Os valores não representam um escore de doença. [S3]

| Descritor | Unidade do erro | native04 | prob_035 | prob_030 | band_only |
| --- | --- | --- | --- | --- | --- |
| Intensidade média | níveis de cinza | 4,76389 | 4,74130 | 4,71423 | 5,08412 |
| P90 | níveis de cinza | 6,61097 | 6,73405 | 6,69558 | 8,98219 |
| Razão córtex/CEC global | pp | 8,80814 | 8,65451 | 8,66400 | 8,65541 |
| Razão córtex/medula global | pp | 12,40317 | 12,07716 | 11,92950 | 13,40528 |
| Razão córtex/medula near_05 | pp | 12,26153 | 12,68587 | 12,97880 | 14,10388 |
| Contraste GLCM | adimensional | 0,08205 | 0,08458 | 0,08331 | 0,11237 |
| Homogeneidade GLCM | adimensional | 0,01261 | 0,01246 | 0,01227 | 0,01619 |

Exemplos de contrastes contra `native04`, mantendo resultados favoráveis,
inconclusivos e desfavoráveis: [S3]

- `.30`, intensidade média: **−0,049666** níveis de cinza,
  IC95% **[−0,143356; 0,046039]**.
- `.35`, razão córtex/CEC: **−0,153626 pp**, IC95%
  **[−0,325631; −0,015398]**. A diferença direta `.30 − .35` para esse
  descritor é **+0,009486 pp [−0,063001; 0,090946]**.
- `.30`, razão córtex/medula global: **−0,473677 pp**,
  IC95% **[−1,233201; 0,026567]**.
- `.30`, razão córtex/medula `near_05`: **+0,717267 pp**,
  IC95% **[−0,043532; 1,863462]**.
- `band_only`, P90: **+2,371225** níveis de cinza,
  IC95% **[0,357144; 4,439694]**.
- `band_only`, contraste GLCM: **+0,030320**,
  IC95% **[0,009078; 0,053663]**.

O G3b tem sinais adicionais com `.30`: intensidade média
**−0,099276 [−0,199472; −0,004659]** e desvio padrão
**−0,142155 [−0,235329; −0,056359]** níveis de cinza de ΔMAE.
São efeitos exploratórios pequenos, não uma comparação pareada de
superioridade entre G3b e G6g. [S3]

### Área do setor 2

A área usa 49 imagens/39 exames. O aumento de erro com `.30` aparece nos
quatro modelos e também na comparação direta com `.35`. O setor é geométrico;
uma interpretação anatômica exige examinar a orientação das imagens. [S3]

| Modelo | MAE native04, px | MAE prob_030, px | Δ .30 − native04, px [IC95%] | Δ .30 − .35, px [IC95%] |
| --- | --- | --- | --- | --- |
| G3b | 1.255,979 | 1.301,022 | +45,043 [16,060; 75,106] | +24,645 [12,636; 38,008] |
| G6g_none | 1.344,659 | 1.392,334 | +47,675 [19,664; 75,059] | +21,985 [6,091; 37,259] |
| G6g_mean | 1.344,499 | 1.387,785 | +43,286 [10,422; 73,121] | +21,288 [4,852; 36,485] |
| G6g_individual | 1.347,599 | 1.389,750 | +42,150 [7,611; 71,992] | +21,876 [5,514; 36,903] |

Em contrapartida, a área do setor 1 no G6g_individual melhora com `.35`,
ΔMAE **−51,186 px [−102,560; −10,004]**. Uma média global, portanto, não
substitui o exame da distribuição espacial. [S3]

## Disponibilidade e comparabilidade histórica

| Família de descritores | H4a.1: imagens/exames | G6h.3b: imagens/exames |
| --- | --- | --- |
| Globais do córtex, 11 campos | 49/39 | 49/39 |
| Relações globais, 6 campos | 49/39 | 49/39 |
| Relações near_05, 3 campos | 48/38 | 47/37 |
| Áreas/frações setoriais, 6 campos | 49/39 | 49/39 |
| Intensidade/textura do setor 1, 5 campos | 40/33 | 40/33 |
| Intensidade/textura do setor 2, 5 campos | 46/37 | 45/36 |
| Intensidade/textura do setor 3, 5 campos | 38/33 | 38/33 |

Os oito descritores cuja média agregada `native04` muda em relação à H4a.1
são precisamente os três de `near_05` e os cinco de intensidade/textura do
setor 2, cujas coortes mudaram. Por exemplo, o MAE da média cortical no setor
2 da variante individual passa de **4,388998 para 3,997080** com a redução
de 46/37 para 45/36 casos: isso não é uma melhora do modelo de controle.
Seus perfis individuais têm replay registrado. [S3, S6]

A disponibilidade isolada de um braço é diferente da interseção usada no
MAE. Não se pode remover `band_only` dessa interseção ou identificar os
exames excluídos usando apenas as médias agregadas. Essas questões exigem as
tabelas individuais locais, usadas pela G6h.3c. [S3]

## Controle geométrico e próximos passos

`band_only` reduz o Dice cortical A1 nos quatro modelos e reduz a IoU medular
nos quatro modelos e nos dois leitores, com intervalos inteiramente
desfavoráveis para essas comparações. Também piora P90, contraste GLCM e
homogeneidade GLCM nos quatro modelos. Uma razão isolada semelhante à de um
candidato probabilístico não compensa esse conjunto de regressões. [S2–S3]

A recomendação é manter `native04`, preservar `.35` e `.30` para comparação
e inspecionar os casos por exame antes de um novo treino. `.35` pode ser
priorizada na inspeção por sua expansão mais moderada e menor deterioração
da área do setor 2; essa prioridade não comprova superioridade. [S2–S4]

A [G6h.3c](G6h3c.md) organiza os mapas de acertos/perdas e os efeitos locais
nos 41 descritores, destacando oito campos no visualizador. Ela deverá
explicitar os casos excluídos e apoiar uma ablação futura do recorte, guias e
contexto. **A auditoria G6h.3c ainda não foi executada com os dados reais nesta
análise.** Nenhum checkpoint foi sobrescrito ou cápsula promovida. [S1, S5]

## Limitações

- A análise recebida contém agregados. Não houve nova inferência nem
  recomputação do bootstrap nesta avaliação.
- Integridade de arquivos e consistência aritmética não constituem, sozinhas,
  validação científica do método.
- A coorte foi reutilizada; `prior_test_exposure=true`, `exploratory=true` e
  `test_access=false` estão registrados. Não se trata de teste externo
  independente.
- Os descritores são correlacionados e os intervalos não foram ajustados
  para multiplicidade. Contar resultados com intervalo fora de zero não
  fornece um escore global de eficácia.
- A discrepância A1–A2 contextualiza a variabilidade entre anotações; não é
  um teto absoluto de desempenho nem evidência de superioridade clínica.
- Segmentação e descritores computacionais ainda não validam fibrose.

## Fontes e rastreabilidade

Este registro resume a análise concluída do pacote
`capsule_propagation_bundle.zip`, sem copiar imagens individuais ou tabelas
por paciente para o repositório.

| Referência | Fonte recebida |
| --- | --- |
| S1 | `run_report(2).json`, `preflight(2).json`, `execution(2).log` e diagnósticos internos do ZIP. |
| S2 | `G6h.3b/overlap_summary.csv` e `overlap_contrasts.csv`; comparações globais usam `A1__sector_0` e `A2__sector_0`. |
| S3 | `matched_summary.csv`, `contrasts.csv`, `coverage.csv`, `feature_coverage.csv` e `feature_dictionary.csv` da G6h.3b. |
| S4 | `change_summary.csv` e `change_contrasts.csv` da G6h.3b. |
| S5 | `G6h.3b/protocol.json`, `replay_summary.csv`, manifesto e protocolos de origem incorporados. |
| S6 | `H4a.1/matched_summary.csv` e protocolos do pacote anterior `cortical_validation_bundle(1).zip`. |
| C1 | [Produtor da G6h.3b no commit e4fd1da](https://github.com/0rakul0/kidney/blob/e4fd1da5179b604645d7d73fb5e39048e1598653/src/segmentation/experiments/capsule_propagation_audit.py). |
| C2 | [Definições e agregação no mesmo commit](https://github.com/0rakul0/kidney/blob/e4fd1da5179b604645d7d73fb5e39048e1598653/src/segmentation/experiments/capsule_propagation.py). |

| Artefato | SHA256 |
| --- | --- |
| Pacote recebido | `d41847f8f3f6503300fdc57c2bf1e75de3d0a5b7070898510ad04fc93fb1f349` |
| Selo G6h.3b | `67b086b237f4396f459f3e8a72c14dae3f81477674e80cee143e05ce6e87ee4a` |
| Selo G6h.3a | `b7cdae6b0e331ba052bbd189eec0488d18a755c7dc53a2741066efe14be08ef1` |
| Selo H4a.1 | `62c75681ed36e0327060da2863a4a3fb0fc1f50c58f81951d3f3e2f3442657bf` |
