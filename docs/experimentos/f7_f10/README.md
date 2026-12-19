# F7 a F10 · Especialistas intrarrenais em resolução nativa

A F8 é a principal candidata para replicação pela estabilidade da IoU média e pela correspondência entre região e especialista. A F7 ficou próxima na IoU média e obteve o melhor F1 de contorno cortical contra A1. A F10 teve a maior média de IoU cortical contra o consenso, com a maior dispersão entre sementes. Nenhum modelo foi promovido.

## Validação contra o consenso

Percentuais em média ± desvio padrão amostral das três sementes. A referência inclui 49 imagens de 39 exames com duas anotações completas. A média de primeiro plano atribui o mesmo peso a córtex, medula e complexo ecogênico central (CEC). A coluna de latência é a mediana de 150 inferências individuais por arquitetura.

| Variante | Dice | IoU | IoU córtex | IoU medula | IoU CEC | ms |
|---|---:|---:|---:|---:|---:|---:|
| F7 · Balanceamento | 68,66 ± 0,64 | 54,71 ± 0,83 | 41,72 ± 0,31 | 53,48 | 68,93 | 52,95 |
| F8 · Supervisão do roteador | 68,64 ± 0,06 | 54,85 ± 0,11 | 41,88 ± 0,60 | 53,09 | 69,60 | 50,58 |
| F9 · HRNet | 67,91 ± 0,42 | 53,72 ± 0,50 | 41,71 ± 0,29 | 51,64 | 67,82 | 94,45 |
| F10 · Combinação | 67,78 ± 0,48 | 53,72 ± 0,82 | 42,28 ± 1,47 | 51,31 | 67,56 | 91,83 |

A diferença de IoU média da F8 frente à F7 foi de +0,14 ponto percentual (IC 95% de −0,39 a +0,71). A vantagem cortical da F10 sobre a F8 foi de +0,40 ponto (−0,85 a +1,59). Ambos os intervalos incluem zero. A F8 superou a F10 em 1,14 ponto de IoU média (0,12 a 2,21). As comparações são exploratórias, sem ajuste por multiplicidade. Na referência A1 de 50 imagens, a F7 liderou a IoU média com 56,44%, seguida pela F8 com 56,31%, F10 com 55,64% e F9 com 55,40%.

Na época 5, antes das paradas, a IoU média contra o consenso foi 52,28% (F7), 52,50% (F8), 52,65% (F9) e 52,73% (F10). Na rodada anterior a F5 chegou a 52,25% em cinco épocas com uma semente. A E4 teve 54,30% de IoU média e 42,89% de IoU cortical com inicialização previamente treinada. A diferença de orçamento e sementes limita a atribuição dos ganhos à arquitetura. Para separar esses efeitos, a próxima comparação deve incluir a F5 com as mesmas três sementes e o mesmo critério de parada.

## Roteamento observado

Percentual médio do peso atribuído ao especialista da própria estrutura nas regiões marcadas por A1, após interpolar os mapas de roteamento e agregar por imagem e semente.

| Modelo | Córtex | Medula | CEC | F1 de contorno cortical em A1 |
|---|---:|---:|---:|---:|
| F7 | 26,03 | 29,48 | 31,18 | 27,10 |
| F8 | 70,97 | 68,75 | 86,93 | 26,29 |
| F9 | 19,74 | 28,87 | 31,57 | 23,89 |
| F10 | 70,67 | 65,51 | 72,28 | 24,29 |

O especialista de CEC recebeu 15,89% do peso na medula na F8, ante 66,63% na F5 histórica. O balanceamento da F7 distribuiu os pesos globais entre 23,08% e 26,56% por especialista no rim previsto. Essa distribuição uniforme por si só não garante correspondência anatômica. Os pesos medem roteamento e não demonstram a contribuição causal de cada ramo. O contorno usa erosão 3×3 e tolerância euclidiana de dois pixels nativos.

## Desenho e parada antecipada

Cada célula abaixo registra a melhor época e a última época executada. Foram 188 épocas de treino e 12 avaliações iniciais, sem lotes pulados. Para economizar espaço, conservamos os pesos de maior IoU de cada execução e as métricas de todas as épocas.

| Modelo | Semente 42 | Semente 123 | Semente 2026 | Parâmetros |
|---|---:|---:|---:|---:|
| F7 | 16 / 21 | 18 / 23 | 8 / 13 | 30.681.706 |
| F8 | 10 / 15 | 19 / 24 | 13 / 18 | 30.681.706 |
| F9 | 4 / 8 | 10 / 15 | 8 / 13 | 34.503.354 |
| F10 | 4 / 9 | 15 / 15 | 9 / 14 | 34.503.354 |

- Alunos inicializados do zero a partir do desenho da F5, com duas ConvNeXt independentes em 256 e 384, Swin em 512, entrada nativa, atenção cruzada e quatro especialistas densos. F9 e F10 usam os quatro fluxos da HRNet W18 Small V2 no extrator de detalhe nativo. As demais variantes usam CNN. As saídas são restauradas ao tamanho original e recortadas pela cápsula prevista fora da amostra. Nenhum aluno usa U-Net como base.
- O protocolo mantém 234 imagens de treino, com 225 pares completos e nove casos incompletos de A2 em que se usa A1. Cada anotador tem metade do voto pixel a pixel nos pares. As 51 imagens de teste ficaram reservadas. Os professores U-Net e DeepLab congelados fornecem alvos idênticos para todas as execuções. Foram conferidos os hashes de geometria, divisões, anotações, pesos e tabelas dos professores.
- Objetivo comum de Dice probabilístico mais 0,5 × KL a temperatura 2 e 0,1 × média das perdas auxiliares de Dice e BCE. AdamW, taxa 0,0003, decaimento 0,01, norma máxima de gradiente 1, lotes de até dois, FP16 com escalonamento dinâmico. A ordem de amostragem e as inversões horizontais são pareadas pela semente.
- F7 e F10 acrescentam 0,05 × quatro vezes a soma dos desvios quadráticos da utilização média de cada especialista frente a 25% no lote. F8 e F10 acrescentam 0,1 × entropia cruzada entre o roteamento e os votos anatômicos. O especialista de bordas recebe metade da fração de votos de borda, ponderada pela massa anatômica. O restante é distribuído entre as três classes. As regiões fora da cápsula, fundo puro e preenchimento não contribuem para a supervisão do roteador. Os votos são agregados em células 8×8. F9 não recebe esses dois termos. Nenhuma variante usa a penalidade periférica da F6.
- Máximo de 30 épocas. A parada ocorre após cinco épocas consecutivas sem ganho acumulado de pelo menos 0,001 de IoU média em A1 frente à última melhoria que atingiu o limiar. A seleção salva qualquer máximo estrito entre as épocas treinadas, inclusive ganhos menores. Por isso a melhor época pode coincidir com a parada. A escolha pela mesma validação limita a generalização.
- Nos contrastes por arquitetura, as diferenças das três sementes foram primeiro calculadas por imagem e depois agregadas por 10.000 reamostragens pareadas de exames. Os intervalos são condicionais às sementes e aos pesos selecionados. As sementes não foram tratadas como novos pacientes.
- As 600 previsões foram recalculadas após recarregar os 12 pesos e conferidas contra a IoU por imagem. Os PNGs contêm 0 fundo, 1 córtex, 2 medula, 3 CEC. Medição FP32 em RTX 3050 por recorte, três aquecimentos, sem leitura ou segmentação prévia da cápsula. As condições de carga da máquina podem afetar as latências.

## Arquivos

- comparacao_sementes.csv reúne médias e desvios das três sementes em cinco referências. comparacao.csv apresenta as execuções separadas. contrastes.csv traz 396 comparações entre arquiteturas. diferencas.csv contém 4.356 comparações entre execuções individuais.
- modelos.csv inclui hashes dos pesos, parâmetros, memória, tempos, época selecionada e duração dos treinos. treino.csv registra as perdas, a utilização dos especialistas e a parada. As colunas dice, focal e boundary são perdas de validação. train_dice_loss, train_kl, train_experts, train_balance, train_router_ce e train_objective registram componentes do treino. Os dois termos de roteamento são medidos em todos os modelos e aplicados conforme o protocolo.
- epocas.csv e imagens.csv incluem todas as épocas e referências, com 49.400 registros de imagem incluindo repetições. Os arquivos de bordas, atenção, roteamento e inferência detalham os melhores pesos. As métricas nos CSVs são frações. Campos vazios indicam medidas inaplicáveis.
- Executar na raiz do projeto com a .venv e os dados e professores originais. O módulo src.segmentation.experiments.run_f7_f10 pula execuções completas. Para outra rodada, escolher um ROOT novo nesse módulo. Depois executar src.segmentation.experiments.report_f7_f10 com --verify usando Python -m. O empacotamento local da primeira série usa scripts/pack_f7_f10.py. Os dados por imagem incluem identificadores e devem permanecer sob controle de acesso.
