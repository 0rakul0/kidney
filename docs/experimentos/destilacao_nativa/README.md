# Destilação intrarrenal em resolução nativa

[Comparação das redes](tabelas.md) · [Resultados por modelo](comparacao.csv) · [Histórico da aluna](epocas.csv) · [Diferenças pareadas](diferencas.csv) · [Métricas por caso](por_imagem.csv) · [Protocolo e resultados](metricas.json)

## Texto para resultados e discussão

Nas 50 imagens de validação, a U-Net aluna partiu de IoU média de 0,4368. Após a destilação nativa, o melhor resultado ocorreu na quarta época, com IoU média de 0,4847 e Dice médio de 0,6239. O consenso dos professores atingiu IoU média de 0,4701. A diferença de 0,0146 em relação ao consenso apresentou intervalo exploratório de 95% de −0,0009 a 0,0319.

O ajuste somente com Dice Loss apresentou IoU média de 0,4894. A diferença da nova aluna contra esse controle foi de −0,0046 (intervalo de 95% de −0,0148 a 0,0085). A destilação apresentou IoU maior no complexo ecogênico central (0,5886 contra 0,5769) e menor no córtex (0,3881 contra 0,4003) e na medula (0,4775 contra 0,4909). Os intervalos por estrutura também incluem zero. Essa rodada não estabelece vantagem de acrescentar a destilação ao ajuste supervisionado nativo.

A geração das previsões de referência dos professores levou 42,10 segundos. As cinco épocas de ajuste somaram 340,97 segundos, sem incluir validação. A aluna manteve 7.766.084 parâmetros e apresentou tempo mediano de inferência intrarrenal de 21,61 ms por imagem na RTX 3050. O pico de memória alocada pelo PyTorch durante a fase da aluna foi de 3.462 MiB. Ao carregar os pesos selecionados na rotina intrarrenal da Curadoria Web, a IoU média nos mesmos recortes foi 0,48471, comparada a 0,48473 na avaliação experimental.

Na triagem dos 234 casos de treino, nenhuma pseudomáscara de córtex ficou vazia. O Dice cortical médio entre professores foi de 0,7085. Entre a pseudomáscara de consenso e a anotação manual, a média foi 0,5200. Em 92 casos, o Dice cortical entre o consenso e a anotação ficou abaixo de 0,50. A fila usa esse valor para orientar a revisão. As sugestões aguardam avaliação humana.

## Método

Retreinamos a U-Net intrarrenal de 32 canais iniciais usando as previsões da U-Net de 64 canais iniciais e da DeepLabV3 com ResNet-50. As professoras permaneceram em modo de avaliação com os pesos congelados. Os três modelos partiram de pesos previamente treinados a 256 × 256. Nesta rodada, as duas professoras e a aluna usaram os pixels nativos do mesmo recorte. A rede de cápsula não foi retreinada. Os contornos de cápsula vieram da etapa anterior, que processou imagens a 256 × 256 e projetou a máscara sobre a imagem original.

Usamos 234 imagens de 190 exames para treino e 50 imagens de 40 exames para validação. Os três modelos de cápsula geraram cada recorte sem treinar no respectivo exame. Apenas a geração das cápsulas segue essa divisão fora da amostra. As professoras intrarrenais já viram os exemplos de treino na etapa anterior. Por isso, a concordância das pseudomáscaras com referências de treino é descritiva e não mede generalização. A avaliação comparativa utiliza exclusivamente a validação e preserva os 51 exemplos de teste.

Cada recorte preserva dimensões e proporção. Os canais contêm o ultrassom após CLAHE, a imagem multiplicada pela máscara da cápsula e a própria máscara. O lote usa preenchimento à direita e abaixo até múltiplos de 16. Excluímos essas margens de ambas as perdas e retiramos o preenchimento antes de reconstruir a previsão. A validação usa uma imagem por vez, sem redimensionar o recorte ou o mapa de probabilidades.

Calculamos a média aritmética das probabilidades por pixel das professoras, atribuímos fundo fora da cápsula e armazenamos o resultado em precisão de 16 bits. A aluna recebe a anotação manual e essas probabilidades. O objetivo de treino soma a Dice Loss das três estruturas a 0,5 vez a divergência KL com temperatura 2 e compensação pelo quadrado da temperatura. O espelhamento horizontal afeta conjuntamente imagem, rótulo e probabilidades. O treino usou cinco épocas, AdamW, taxa de aprendizado de 0,00002, decaimento de pesos de 0,00001, lote de quatro e semente 42. Para isolar a contribuição da destilação, o controle segue o mesmo protocolo com Dice Loss apenas.

Selecionamos a época com maior IoU média entre as épocas 1 e 5. A época zero registra o desempenho da aluna inicial. O controle corresponde à condição nativa do experimento anterior. Verificamos o ponto de partida por imagem. As métricas consideram a imagem completa, inclusive áreas corticais excluídas pela cápsula prevista. Calculamos médias das três classes internas por imagem e depois das 50 imagens. O avaliador atribui 1 se a classe estiver ausente tanto na previsão quanto na referência. Os intervalos exploratórios usam 10.000 reamostragens pareadas por exame. A escolha de época na validação e a execução com apenas uma semente limitam a interpretação.

## Pseudomáscaras locais

O diretório results/distill_native_01/pseudomasks guarda os candidatos de treino para revisão. A exportação recalcula a média dos mesmos professores com os mesmos tensores de entrada. Os PNGs não serviram como alvo rígido na destilação. As probabilidades contínuas forneceram a supervisão auxiliar. A referência manual permaneceu intacta.

- index.html abre as sobreposições do córtex em ordem crescente de Dice com a referência. O amarelo indica a referência do anotador 1 e o azul-claro indica a sugestão.
- labels contém PNGs na dimensão da imagem completa. O código 0 representa fundo, 1 córtex, 2 medula e 3 complexo ecogênico central.
- cortex contém PNGs binários com valores 0 e 255. probabilities contém os mapas de quatro canais no recorte nativo, na ordem dos códigos acima.
- review.csv registra origem, posição e dimensões do recorte, concordância entre professores e comparação com a referência manual. Todos os candidatos aguardam revisão. O número na galeria é a posição na fila de treino, independente do índice de caso da validação.

## Reprodução

Os módulos usam os arquivos locais de results/cortex_full_oof e os pesos em models. Para uma nova execução, use um diretório ainda inexistente.

~~~powershell
.venv/Scripts/python.exe -m src.segmentation.experiments.distill_native_inner --output results/distill_native_repro
.venv/Scripts/python.exe -m src.segmentation.experiments.export_native_teachers --run results/distill_native_repro
.venv/Scripts/python.exe -m src.segmentation.experiments.report_native_distillation --run results/distill_native_repro --dest results/distill_native_repro/report
~~~

Para uso experimental na Curadoria Web, mantenha best.pth junto de best.meta.json. A variável CURATORIA_INTRARENAL_CHECKPOINT seleciona o arquivo de pesos. O campo resolution com valor native nos metadados ativa o processamento nativo da região intrarrenal. A seleção padrão da aplicação permanece inalterada.

