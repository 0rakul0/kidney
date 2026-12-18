# Efeito do ajuste nativo dos professores na destilação intrarrenal

[Resultados antes e depois](rodadas.md) · [Comparação por estrutura](antes_depois.csv) · [Custos por rede](custo.csv) · [Todas as épocas](todas_epocas.csv) · [Avaliação por imagem](todos_casos.csv) · [Resultados consolidados](comparacao_rodadas.json)

## Objetivo

Investigar se adaptar a U-Net e a DeepLabV3 ao tamanho original dos recortes melhora o aprendizado da U-Net filha. A rodada anterior calculou as previsões dos professores na resolução nativa usando pesos treinados a 256 × 256. Nesta rodada, os professores também passaram por ajuste supervisionado em resolução nativa antes de gerarem as probabilidades para a destilação.

## Texto para resultados e discussão

Na validação, o ajuste dos professores em resolução nativa aumentou a IoU média da U-Net de 0,4525 para 0,4853 e a da DeepLabV3 de 0,4510 para 0,5111. O consenso, calculado pela média das probabilidades por pixel, passou de 0,4701 para 0,5152. A diferença pareada de 0,0450 apresentou intervalo exploratório de 95% de 0,0314 a 0,0595. Ambos os professores atingiram a maior IoU média na quarta época.

A U-Net filha atingiu a maior IoU média na terceira época. Em comparação com a destilação anterior, o Dice médio passou de 0,6239 para 0,6292 e a IoU média de 0,4847 para 0,4917. A IoU aumentou em 32 das 50 imagens, com diferença média de 0,0070 e intervalo de 95% de −0,0007 a 0,0149. A diferença contra a filha ajustada apenas com Dice Loss foi de 0,0023 (−0,0060 a 0,0134). Os resultados ainda não permitem confirmar vantagem da segunda destilação sobre esses dois controles.

O córtex apresentou a maior diferença positiva na filha entre rodadas. A IoU passou de 0,3881 para 0,3995 no córtex, de 0,4775 para 0,4809 na medula e de 0,5886 para 0,5947 no CEC. Os três intervalos de diferença incluem zero. Em relação ao novo consenso, a filha ficou 0,0235 abaixo em IoU média. A maior diferença ocorreu no CEC (−0,0347), seguido da medula (−0,0310) e do córtex (−0,0047).

A filha manteve 7.766.084 parâmetros e executou a inferência intrarrenal em 21,55 ms por imagem na mediana. Os professores somam 73.039.052 parâmetros. A rotina intrarrenal da Curadoria Web reproduziu a IoU média de 0,4917 nos mesmos 50 recortes ao carregar os novos pesos em um processo isolado. A configuração padrão da aplicação e os pesos anteriores permanecem inalterados.

### Pseudomáscaras de treinamento

O Dice cortical médio entre consenso e referência manual passou de 0,5200 para 0,6222. A concordância entre os professores passou de 0,7085 para 0,7146. Em 211 de 234 imagens, aumentou a concordância do consenso com a referência manual. A quantidade de casos com Dice cortical abaixo de 0,50 caiu de 92 para 48. Essa é uma medida descritiva de treino, sem interpretação como validação independente.

A nova fila contém duas previsões sem córtex. Os itens 002 e 004 da nova galeria correspondem aos casos 220 e 082 da revisão original. A máscara de cápsula utilizada em ambos exclui 100% dos pixels corticais de referência. Antes de corrigir a segmentação interna, é preciso verificar o contorno externo. Todas as pseudomáscaras continuam pendentes de revisão humana.

[Resultados por pseudomáscara](pseudomascaras.csv) · [Resumo das duas rodadas](pseudomascaras.json)

## Desenho experimental

Usamos 234 imagens de 190 exames para treinamento e 50 imagens de 40 exames para validação. Mantivemos os 51 exemplos de teste fora da avaliação e da escolha dos pesos. Cada imagem recebeu um contorno de cápsula previsto por um modelo que não treinou naquele exame. A divisão separa exames e não garante separação por paciente. Os professores intrarrenais tiveram acesso ao conjunto de treino. A independência por exame na geração dos recortes se refere à rede de cápsula.

A resolução nativa se aplica à U-Net e à DeepLabV3 intrarrenais e à filha. Os contornos externos permanecem os mesmos da rodada anterior. O modelo de cápsula usou 256 × 256 e a máscara voltou à grade original. A região intrarrenal preserva a proporção da imagem e o tamanho de cada pixel. Os três canais contêm a imagem após CLAHE, a imagem mascarada e a máscara da cápsula. Hashes SHA-256 verificam a identidade dos 284 tensores de entrada, dos pesos iniciais e das divisões por exame. O preenchimento à direita e abaixo completa múltiplos de 16. A função de perda exclui o preenchimento e a avaliação restaura as dimensões da região.

### Ajuste dos professores

Cada professor partiu do respectivo arquivo original. Ajustamos os parâmetros treináveis por cinco épocas com AdamW, taxa de aprendizado de 0,00002, decaimento de pesos de 0,00001, semente 42, precisão mista e espelhamento horizontal. A função objetivo soma entropia cruzada e Dice Loss das estruturas internas. A DeepLabV3 recebe ainda 0,4 vez a entropia cruzada da saída auxiliar. Mantivemos fixas as médias e variâncias acumuladas da normalização por lote, com parâmetros afins treináveis.

O lote lógico contém até quatro imagens. Para limitar o uso de memória, subdividimos os lotes acima de 820.000 pixels com preenchimento na U-Net ou 460.000 na DeepLabV3. Uma região maior entra inteira, sozinha. Os gradientes de cada sublote recebem peso proporcional ao número de imagens. A Dice Loss é calculada em cada sublote. A média ponderada dessas perdas não é necessariamente idêntica à perda calculada sobre um lote único.

### Segunda destilação

Selecionamos a época de maior IoU média de validação para cada professor e congelamos os pesos selecionados. A filha partiu dos mesmos pesos anteriores ao primeiro ajuste nativo, evitando que a nova rodada acumulasse épocas extras de treino. A combinação usa a média das probabilidades dos professores por pixel com classe de fundo fora da cápsula. O objetivo soma a Dice Loss manual e 0,5 vez a divergência KL, com temperatura 2 e compensação pelo quadrado da temperatura.

A filha manteve cinco épocas, AdamW, taxa de aprendizado, regularização, lote de quatro, ordem das imagens, semente e espelhamento da rodada anterior. A época zero registra o ponto de partida. O histórico inclui também Focal Loss e Boundary Loss como medidas de validação, sem incluí-las na função objetivo da filha. Os PNGs de consenso servem para inspeção. A destilação usa as probabilidades contínuas e as referências manuais permanecem intactas.

## Como interpretar os resultados

A métrica primária é a média da IoU no córtex, medula e complexo ecogênico central (CEC), primeiro por imagem e depois pelas 50 imagens. O modelo gera probabilidades no próprio recorte e o avaliador compara a previsão reconstruída com a referência inteira. Na ausência simultânea de uma classe na referência e na previsão, o código do projeto atribui 1 a essa classe. O melhor ponto de cada ajuste é a época com maior IoU média entre as cinco, sem incluir a época zero.

As diferenças usam os valores sem arredondamento. Calculamos intervalos percentis de 95% por 10.000 reamostragens pareadas de exames, com reposição e semente 42. Cada reamostragem preserva as imagens de cada exame e a ponderação por imagem. Os intervalos são exploratórios. A validação serviu para selecionar os pesos dos dois professores e da filha. A análise usa uma semente e não corrige a seleção de modelos ou as múltiplas comparações.

A duração de treino inclui apenas as épocas de otimização. O pico de memória mede a alocação do PyTorch, em MiB. A latência é a mediana do processamento de uma região por vez, em precisão simples, após três aquecimentos na RTX 3050. Os tempos não incluem a cápsula nem leitura ou preparação da imagem. Cargas simultâneas na GPU e a execução em momentos diferentes podem alterar essa comparação.

## Reprodução

Execute da raiz do projeto em um ambiente com as dependências originais e CUDA. O ajuste parte dos arquivos da primeira rodada e dos recortes em results/cortex_full_oof. Os caminhos de saída abaixo são separados dos arquivos entregues.

~~~powershell
.venv/Scripts/python.exe -m src.segmentation.experiments.fit_native_teachers --output results/repro_pais
.venv/Scripts/python.exe -m src.segmentation.experiments.distill_native_inner --parents results/repro_pais --output results/repro_filha
.venv/Scripts/python.exe -m src.segmentation.experiments.export_native_teachers --run results/repro_filha
.venv/Scripts/python.exe -m src.segmentation.experiments.report_native_distillation --run results/repro_filha --dest results/repro_relatorio
.venv/Scripts/python.exe -m src.segmentation.experiments.compare_native_parents --parents results/repro_pais --new results/repro_filha --dest results/repro_relatorio
~~~

