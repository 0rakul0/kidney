# Ajuste da segmentação intrarrenal com recortes previstos

[Resultados por modelo, estrutura e perda](tabelas.md) · [Métricas completas](metricas.csv) · [Histórico por época](epocas.csv) · [Protocolo e métricas em JSON](metricas.json)

## Texto para a seção de resultados

Avaliamos quatro estratégias de ajuste da U-Net intrarrenal destilada com a cápsula prevista. As quatro variantes partiram dos mesmos pesos e usaram 234 imagens de 190 exames para treino e 50 imagens de 40 exames para validação. Em cinco épocas, nenhuma variante superou a IoU média da rede original (0,6082). Entre os ajustes, a Dice Loss apresentou a maior IoU média (0,5938), seguida pela soma de Dice Loss, Focal Loss e Boundary Loss (0,5905), pela Focal Loss (0,5838) e pela Boundary Loss (0,5789). A redução da própria função de perda não se traduziu em melhora da sobreposição na resolução original. Por exemplo, o ajuste com Focal Loss reduziu essa perda de 0,2323 para 0,1636 na validação, enquanto a IoU média caiu de 0,6082 para 0,5838.

Na mesma amostra, o uso do contorno manual em lugar da previsão da cápsula elevou a IoU média da aluna original de 0,6082 para 0,6382. O córtex apresentou a maior diferença entre as duas condições (0,5135 com contorno previsto e 0,5837 com contorno manual). A medula passou de 0,6006 para 0,6113 e o complexo ecogênico central (CEC) de 0,7104 para 0,7197. O contorno manual serve como controle para estudar a influência do recorte. A validação indica que vale revisar os casos de maior divergência cortical antes de alterar a arquitetura.

## Protocolo

- O conjunto regions_multiclass_annotator_1_grouped separa os dados por exame. O script verifica se identificadores de exame ou hashes de imagem do manifesto se repetem entre as partições. Não há garantia de separação por paciente. As 51 imagens de teste ficaram fora do ajuste e da avaliação nesta rodada.
- A cápsula permanece fixa. A mesma U-Net de cápsula gera recortes para o treino e a validação. Como a cápsula já viu o conjunto de treino, a distribuição dos erros nesses recortes pode diferir da validação. Uma próxima comparação pode gerar recortes de treino com previsões fora da amostra.
- Cada execução começa com os pesos da aluna intrarrenal destilada. O ajuste usa supervisão manual, sem nova destilação. AdamW, taxa de aprendizado 0,00002, decaimento de pesos 0,00001, lote de 8, semente 42 e espelhamento horizontal com probabilidade de 50% por lote. Não houve escolha de pesos relativos para favorecer uma perda.
- A entrada tem três canais de 256 × 256 pixels, com imagem após CLAHE, imagem mascarada e máscara da cápsula. Para a perda, o alvo recortado recebe classe de fundo fora da cápsula prevista. Para a métrica final, a referência manual permanece inteira. O avaliador interpola as probabilidades de volta à imagem original antes de escolher a classe, como na Curadoria Web. Assim, um recorte incompleto penaliza a IoU.
- A Dice Loss usa 1 menos a média do Dice contínuo das três classes internas. A Focal Loss usa gama 2, sem pesos de classe, e inclui o fundo. A Boundary Loss implementada calcula a média do produto das probabilidades das classes internas pelo mapa de distância euclidiana com sinal, negativo no interior, dividido pela maior dimensão da imagem. Classes ausentes recebem mapa zero. O termo pode assumir valores negativos. A variante combinada soma os três termos com coeficiente 1, sem igualar suas escalas.
- As perdas de treino agregam os lotes pelo número de imagens. Na validação, o cálculo das perdas é individual e a média usa todas as imagens. As colunas dice, focal, boundary e combined indicam perdas. As colunas com sufixo _dice ou _iou indicam métricas de segmentação.
- Para Dice e IoU, calcula-se a média de córtex, medula e CEC por imagem, seguida da média das 50 imagens. Quando a classe está ausente tanto na referência quanto na previsão, o avaliador atribui 1, conforme a rotina do projeto. As comparações com os slides anteriores exigem cautela porque mudaram a amostra e o método de reconstrução.
- O melhor ponto de cada treino maximiza a IoU média de validação. Os intervalos percentis usam 10.000 reamostragens pareadas por exame, com reposição, semente 42 e ponderação por imagem. Descrevem a variação na amostra, sem corrigir a seleção da época nem estimar a variação entre treinos. Uma única semente e o uso da validação para seleção limitam a generalização.
- Os controles adicionais usam o modelo original. O espelhamento combina probabilidades da entrada original e da imagem refletida após desfazer a reflexão. O controle a 512 × 512 pixels muda apenas a inferência. Seu resultado não avalia treino em alta resolução.

## Reprodução

Na raiz do projeto, em um diretório de saída ainda inexistente, execute os comandos abaixo. Para preservar os resultados desta rodada, use uma pasta diferente daquela já registrada.

~~~powershell
.venv/Scripts/python.exe -m src.segmentation.experiments.refine_inner_iou --output results/iou_reproducao --epochs 5
.venv/Scripts/python.exe -m src.segmentation.experiments.report_inner_iou results/iou_reproducao results/iou_reproducao/relatorio
~~~

A pasta local results/iou_refino_01 contém os pesos de cada variante, os arquivos por imagem e o protocolo com hashes SHA-256. Os resultados agregados estão nesta pasta de documentação. O experimento usou uma RTX 3050 com PyTorch 2.7.1 e CUDA 11.8. A execução na GPU pode apresentar pequenas diferenças numéricas.

## Verificação adicional com 15 épocas

Após a comparação inicial, repetimos o ajuste com Dice Loss a partir da mesma aluna original por 15 épocas. A maior IoU média ocorreu novamente na quinta época (0,5937, com Dice médio de 0,7306). Na última época, a IoU média foi 0,5889. A extensão não superou a aluna original e não integra a comparação principal de cinco épocas. Essa análise exploratória reutilizou a validação e a semente. Os pesos ativos da Curadoria Web permanecem os mesmos.

[Histórico das 15 épocas](dice_15_epocas.csv) · [Resultado selecionado](dice_15_resumo.json)

O módulo src.segmentation.experiments.extend_inner_dice executa essa verificação na subpasta dice_15 de results/iou_refino_01. Ele exige uma pasta de destino nova para preservar a execução anterior.
