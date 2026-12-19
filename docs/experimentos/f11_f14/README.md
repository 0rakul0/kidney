# F5, F8 e variantes corticais F11–F14

A F8 continua como referência para estudar especialização pela estabilidade da IoU média e pelo roteamento anatômico. A F5 é o controle mais importante para o córtex. Com o mesmo protocolo, a F5 teve a maior IoU cortical e os melhores contornos corticais nos dois anotadores. A vantagem da F8 em IoU média sobre a F5 caiu para 0,067 ponto percentual. Nenhuma variante cortical demonstrou vantagem clara sobre a F8. A aplicação e o conjunto de teste foram preservados.

## Validação contra o consenso de 49 imagens de 39 exames

Médias e desvios padrão amostrais das três sementes em porcentagem. A IoU e o Dice globais são médias das três estruturas, sem fundo. A latência mediana usa 150 recortes por modelo em FP32, lote unitário na RTX 3050, após três aquecimentos por execução. Exclui leitura, cápsula e restauração da máscara.

| Variante | Dice | IoU | IoU córtex | IoU medula | IoU CEC | ms |
|---|---:|---:|---:|---:|---:|---:|
| F5 · Controle repetido | 68,74 | 54,79 ± 0,73 | 42,39 ± 0,84 | 52,99 | 68,98 | 52,53 |
| F8 · Roteador supervisionado | 68,64 | 54,85 ± 0,11 | 41,88 ± 0,60 | 53,09 | 69,60 | 49,76 |
| F11 · Especialista ampliado | 68,65 | 54,78 ± 0,28 | 41,94 ± 0,19 | 53,06 | 69,33 | 53,18 |
| F12 · Atenção à borda | 68,57 | 54,59 ± 0,38 | 42,11 ± 0,15 | 52,81 | 68,86 | 52,28 |
| F13 · Distância | 68,51 | 54,52 ± 0,21 | 41,94 ± 0,29 | 52,63 | 69,01 | 51,48 |
| F14 · Combinação | 68,48 | 54,63 ± 0,19 | 41,88 ± 0,45 | 52,71 | 69,30 | 53,10 |

A diferença F8 menos F5 em IoU média foi de +0,067 ponto (IC 95% de −0,871 a +0,944). No córtex foi de −0,515 ponto (−1,848 a +0,763). Entre os novos modelos, a F12 teve a maior IoU cortical, com diferença de +0,232 ponto sobre a F8 (−0,398 a +0,855). Todos esses intervalos incluem zero. Os resultados são exploratórios. A validação também serviu para selecionar os pesos. As diferenças pareadas por imagem foram agregadas entre sementes antes de 10 mil reamostragens por exame. Os intervalos são condicionais às sementes e sem ajuste por comparações múltiplas.

No ensaio antigo a F5 chegou a 52,25% de IoU contra o consenso em apenas cinco épocas e uma semente. O ganho aparente da F8 nessa comparação misturava os efeitos da arquitetura e do treinamento. A comparação atual mantém os mesmos dados, alvos, hiperparâmetros, sementes, orçamento máximo e critérios de seleção. A duração efetiva varia pela parada antecipada. A ordenação é sensível à referência. Contra A1 nas 50 imagens, a IoU média foi de 56,55% na F5 e 56,31% na F8.

## Correspondência anatômica e contornos

Percentual do peso atribuído ao especialista correspondente na região de A1, após interpolar os mapas e resumir por imagem e semente. O F1 de contorno da máscara final usa erosão 3×3 e tolerância de dois pixels nativos. As colunas de F1 estão em porcentagem.

| Variante | Córtex | Medula | CEC | F1 córtex A1 (50) | F1 córtex A2 (49) |
|---|---:|---:|---:|---:|---:|
| F5 | 30,07 | 45,31 | 31,84 | 27,29 | 26,15 |
| F8 | 70,97 | 68,75 | 86,93 | 26,29 | 25,33 |
| F11 | 71,18 | 69,86 | 85,71 | 26,19 | 25,81 |
| F12 | 69,50 | 72,05 | 84,92 | 26,34 | 25,92 |
| F13 | 67,07 | 70,44 | 84,82 | 26,03 | 25,62 |
| F14 | 71,68 | 71,15 | 83,66 | 26,05 | 24,98 |

O roteamento acompanha melhor a anatomia com supervisão direta. Essa correspondência não mede a contribuição causal dos especialistas. Em particular, a distribuição dos pesos da F8 não levou a ganho demonstrado de segmentação sobre a F5.

## Protocolo e implementações

- Executamos 15 treinos novos com 271 épocas e nenhum lote pulado. Reutilizamos os três treinos da F8 de results/f7_f10_01, com mais 57 épocas. Os 18 melhores pesos foram recarregados e as 900 máscaras foram verificadas em tamanho original. São 328 épocas mais 18 avaliações iniciais. Apenas o melhor checkpoint de cada execução foi guardado, com todas as métricas por época.
- Sementes 42, 123 e 2026, inicialização aleatória independente do aluno U-Net. Os professores congelados U-Net e DeepLab fornecem os alvos de destilação. A rede base contém duas ConvNeXt em 256 e 384, Swin em 512, CNN em resolução nativa, atenção cruzada e quatro especialistas. As variantes F11–F14 herdam a arquitetura e a supervisão da F8. Foram treinadas do zero para manter a comparação.
- Mantivemos as cápsulas previstas fora da amostra. O treino usou 234 imagens, com 225 pares de anotações completas e nove exceções com A1. Cada anotador contribui com metade do voto em cada pixel de um par. A avaliação probabilística compara a previsão discreta à massa dos votos. As 51 imagens de teste ficaram reservadas.
- AdamW com taxa 0,0003, decaimento 0,01, norma máxima 1, lotes de até dois e precisão mista. A melhor época maximiza a IoU média frente a A1, com limite de 30 épocas. A paciência de cinco épocas reinicia após melhora acumulada de 0,001. Qualquer máximo estrito salva pesos, mesmo quando a mudança não reinicia a paciência.
- Objetivo comum de Dice probabilístico mais 0,5 × KL com temperatura 2 e 0,1 × média das perdas auxiliares dos especialistas. F8 e F11–F14 adicionam 0,1 × entropia cruzada do roteador com votos anatômicos e de borda. F5 mantém os especialistas sem supervisão direta do roteador.
- F11 amplia o especialista de córtex para três estágios internos de 384 canais. F12 acrescenta atenção aprendida com a média das bordas corticais dos anotadores. A atenção modula uma correção exclusiva do logit de córtex. O objetivo auxiliar adiciona 0,1 × (Dice Loss + BCE). O Dice direto da cabeça de borda contra a referência probabilística foi de 23,74% na F12 e 23,94% na F14.
- F13 adiciona 0,2 × Smooth L1 com beta 0,05 para uma estimativa geométrica auxiliar usada só no treino. Em cada pixel cortical, somamos as menores distâncias euclidianas até o exterior da cápsula prevista e até a medula do anotador. Dividimos pela raiz da área da cápsula e ponderamos pelos votos corticais válidos. Essa grandeza adimensional não corresponde à espessura clínica em milímetros. F14 combina F11–F13. O erro absoluto médio normalizado nos pares de validação foi de 0,02703 na F13 e 0,02707 na F14.

## Arquivos e reprodução

- resumo.csv compara os seis modelos. comparacao_sementes.csv apresenta médias e desvios para cinco referências. comparacao.csv e modelos.csv detalham cada execução, custos e hashes. contrastes.csv contém os 990 contrastes por arquitetura e diferencas.csv as 10.098 comparações por execução.
- treino.csv, epocas.csv e imagens.csv preservam todas as avaliações, incluindo 85.462 registros de imagem com referências repetidas. Os campos dice, focal e boundary representam perdas de validação. As colunas train_ registram perdas do treino. As tabelas de roteamento, atenção, bordas, tarefas auxiliares e latência incluem resultados por imagem. Os CSVs usam frações. Campos vazios indicam métricas inaplicáveis.
- Executar na raiz do projeto com a .venv, os dados locais e os controles originais. Os módulos src.segmentation.experiments.run_f11_f14 e src.segmentation.experiments.report_f11_f14 são chamados por Python com -m. O primeiro pula treinos completos. scripts/pack_f11_f14.py inclui protocolos, código e as versões anteriores necessárias para reproduzir a F8. Os pacotes locais contêm identificadores de exame. Os PNGs codificam 0 fundo, 1 córtex, 2 medula e 3 CEC.
