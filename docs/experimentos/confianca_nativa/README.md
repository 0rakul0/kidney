# Cápsula em resolução nativa e destilação por confiança

## Resultado principal

A troca da cápsula com o filho anterior congelado elevou a IoU média de 0,4917 para 0,5516, com melhora em 39 de 50 imagens. A diferença foi de +0,0599 (IC exploratório de 95% de +0,0327 a +0,0886). A IoU da cápsula passou de 0,7573 para 0,8266 e o Dice de 0,8452 para 0,9005. A fração média do córtex excluída caiu de 18,97% para 10,28% (10,2846% antes do arredondamento).

| Condição na validação | Dice médio | IoU média | IoU córtex | IoU medula | IoU CEC |
|---|---:|---:|---:|---:|---:|
| Filho 02 e cápsula anterior | 0,6292 | 0,4917 | 0,3995 | 0,4809 | 0,5947 |
| Filho 02 e cápsula nova | 0,6914 | 0,5516 | 0,4478 | 0,5449 | 0,6621 |
| Filho 03 com consenso simples | 0,6905 | 0,5507 | 0,4434 | 0,5489 | 0,6597 |
| Filho 04 com confiança | 0,6914 | 0,5510 | 0,4446 | 0,5501 | 0,6583 |
| Consenso dos professores com cápsula nova | 0,7031 | 0,5661 | 0,4489 | 0,5660 | 0,6832 |

A segunda época foi selecionada nas duas novas destilações. A diferença entre ponderação e controle foi de +0,00028 (IC de 95% de −0,00114 a +0,00223). Frente ao filho 02 nos mesmos recortes, a ponderação teve diferença de −0,00062 (IC de 95% de −0,00692 a +0,00596). Os dados apontam a troca da cápsula como principal fonte de melhora. Não há evidência de benefício adicional da ponderação nesta rodada. A recomendação experimental é manter o filho 02 com a nova cápsula como referência. Os três modelos da cápsula são específicos das divisões de exames. Falta avaliar uma configuração única de implantação em dados independentes.

| Condição | Dice Loss | Focal Loss | Boundary Loss |
|---|---:|---:|---:|
| Filho 02 e cápsula anterior | 0,431991 | 0,272989 | 0,003578 |
| Filho 02 e cápsula nova | 0,388071 | 0,256096 | 0,002996 |
| Filho 03 | 0,390001 | 0,262189 | 0,003425 |
| Filho 04 | 0,386220 | 0,272898 | 0,003363 |

## Como reproduzir e interpretar

Foram mantidos os 234 exemplos de treino de 190 exames e os 50 de validação de 40 exames, com a partição original por exame. Nenhuma das 51 imagens de teste entrou no ajuste ou na avaliação. As imagens têm 640 × 480, 960 × 720, 1024 × 768 ou 1552 × 970 pixels (largura × altura). O treinamento e a inferência recebem a grade original, com preenchimento para compatibilizar dimensões e remoção do preenchimento na saída. Os recortes intrarrenais têm tamanho variável. Há redução espacial interna nas redes. Os pontos de partida incluem pesos históricos treinados a 256 × 256.

### Cápsula

Cada uma das três U-Nets começa com os pesos do seu próprio grupo de exclusão por exame. Cada exame de treino recebe previsão da rede que o excluiu. Cada imagem de validação foi atribuída à mesma rede do experimento anterior, sem exposição de rótulos de validação ao otimizador. A nova camada de entrada é uma convolução aprendida de passo 4 sobre a imagem completa com CLAHE. A saída retorna à grade original por interpolação bilinear interna. A perda combina entropia cruzada binária e Dice na grade completa. Foram usadas 12 épocas, AdamW, taxa de aprendizado 0,00035 e lotes de até seis imagens de mesmo tamanho. A predição usa a média de duas orientações horizontais, limiar 0,40 e maior componente conexo.

A primeira passagem atingiu IoU média de 0,8110 na validação, mas gerou duas cápsulas vazias no treino. Se a máscara ocupa menos de 3% da imagem, o método repete a inferência com estatísticas de normalização da própria imagem, em uma cópia independente do modelo. Conserva a maior das duas máscaras sem consultar a anotação. O ajuste da regra ocorreu após inspeção dos resultados e tem caráter exploratório. Das 11 substituições, 7 aumentaram a IoU e 4 diminuíram. A tabela segunda_passagem.csv identifica todas. Não houve atualização de pesos nessa passagem.

### Revisão técnica das pseudomáscaras

Com os mesmos professores nativos congelados, foi calculada a média das probabilidades de cada classe para cada pixel dos novos recortes. A concordância foi calculada contra a anotação 1 original na imagem inteira, preservando erros da cápsula. Para a revisão, também foram calculadas concordâncias com a segunda anotação e entre os professores. Os professores já foram ajustados nos exames de treino. Apenas os recortes da cápsula são previstos fora da amostra nesse conjunto.

Os 48 casos foram definidos pelo Dice cortical anterior inferior a 0,50. O Dice médio desse grupo passou de 0,3365 para 0,4675. Em 37 houve melhora e 23 chegaram ao limiar. Dos 186 restantes, 8 caíram abaixo do limiar. No conjunto inteiro de treino, a média foi de 0,6222 para 0,6462 e o total abaixo de 0,50 passou de 48 para 33. O arquivo revisao_visual_48.csv contém observações visuais assistidas por IA. A galeria revisao48.html mantém os contornos antigos e novos no mesmo enquadramento.

A triagem segue uma ordem de prioridade. Primeiro, ausência de previsão cortical. Depois, exclusão de mais de 25% do córtex pela cápsula, Dice entre anotadores abaixo de 0,50, Dice entre professores abaixo de 0,50 e demais divergências de contorno. As categorias são descritivas e não estabelecem a causa do erro. Os casos 2 e 12 têm previsão sem interseção com o córtex anotado. O 31 tem previsão cortical vazia. O caso 31 merece atenção especial porque a segunda passagem reduziu a IoU da cápsula mesmo cobrindo a referência cortical. A revisão não substitui validação por especialista. Nenhuma máscara manual foi modificada ou descartada.

### Comparações do filho

A rodada 02 usa os recortes anteriores. O controle 03 e a rodada ponderada 04 usam os mesmos novos recortes, U-Net filha com 7.766.084 parâmetros, inicialização comum, semente 42, lotes de até quatro imagens, AdamW com taxa 0,00002 e cinco épocas. Mudar os recortes pode mudar o agrupamento por tamanho em relação à rodada 02. A avaliação adicional do filho 02 congelado mede o efeito de trocar apenas os recortes na inferência.

A função objetivo mantém Dice supervisionado e 0,5 vezes a divergência KL com temperatura 2. Na rodada 04, a confiança é 1 menos a entropia da probabilidade média dos dois professores dividida por log(4). O peso bruto é 0,1 + 0,9 × confiança. Os pesos são divididos pela média dentro da cápsula em cada lote. Fora da cápsula o peso continua unitário. O preenchimento é ignorado. A ponderação se aplica à KL, sem alterar os alvos manuais. A confiança é uma heurística sem calibração independente. As duas redes podem concordar em uma previsão incorreta.

### Leitura das tabelas

- modelos.csv traz o melhor ponto de cada filho pela IoU média de validação entre as épocas 1 e 5. O tempo de inferência mede a rede intrarrenal em recortes individuais na RTX 3050.
- epocas.csv inclui a inicialização e as cinco épocas. imagens.csv preserva as métricas individuais. As colunas dice, focal e boundary são perdas de validação nos recortes, com alvo condicionado à cápsula prevista. A Boundary Loss é assinada. A coluna combined soma as três perdas para monitoramento. A função otimizada está em train_objective.
- mean_foreground_dice e mean_foreground_iou são médias do córtex, medula e complexo ecogênico central, por imagem, na grade original. Maior é melhor. A mudança da área de recorte afeta a comparação das perdas.
- diferencas.csv usa a segunda condição menos a primeira. Os limites p025 e p975 vêm de 10.000 reamostragens pareadas por exame, com ponderação das imagens preservada. A coluna increased conta imagens em que a métrica aumentou, inclusive para perdas e exclusão cortical, onde aumentar é indesejável. Os intervalos são exploratórios, com uma semente e reutilização da validação para seleção. Não estimam a variação entre treinamentos.
- Os dados por imagem e os pesos são para uso local no projeto. Os pesos ativos e as anotações originais foram preservados.

