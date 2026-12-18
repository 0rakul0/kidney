# Recuperação da cápsula e perda cortical em resolução nativa

## Método e limites

Mantivemos 234 imagens de treino de 190 exames, 50 de validação de 40 exames e as 51 de teste reservadas. As máscaras de cápsula vêm das mesmas três redes com exclusão por exame do treino (OOF). Nenhum recorte foi redimensionado. O preenchimento dos lotes não entra nas perdas. O conjunto de validação já foi usado em rodadas anteriores. As regras foram exploradas após inspeção dos resultados. Os intervalos de confiança são exploratórios, com uma semente e 10.000 reamostragens pareadas por exame. O desempenho em teste permanece desconhecido.

## Como foi feita a recuperação

A versão 02 é a referência com segunda passagem por área. A versão 03 calcula a média de duas medidas de confiança. A primeira é o Dice suave entre as probabilidades médias e a maior região prevista. A segunda é o Dice entre as máscaras binárias das duas orientações horizontais. Os limiares são heurísticos, sem calibração clínica.

Se a confiança é inferior a 0,87 ou a área fica abaixo de 1% da imagem, a rede repete a previsão com normalização por imagem. Para máscaras abaixo de 1%, conserva a alternativa maior. Nos outros casos, quando a segunda previsão ocupa mais de 1% e ganha mais de 0,03 em confiança, substitui a primeira se a confiança inicial for inferior a 0,65. Acima disso, calcula a média das probabilidades. A versão 04 impede que a nova máscara passe do dobro da área original se a primeira já ocupava ao menos 1% da imagem. A versão 05 abre uma exceção se a confiança cai abaixo de 0,40 e a alternativa alcança 0,80. Essa exceção foi explorada após a revisão. Afetou apenas um caso de treino e reproduziu a máscara da versão 02 nesse caso. Não entrou em nenhuma das duas destilações.

| Cápsula | IoU treino | IoU validação | Córtex excluído na validação | IoU intrarrenal com filho 02 fixo |
|---|---:|---:|---:|---:|
| 02 anterior | 0,8160 | 0,8266 | 10,28% | 0,5516 |
| 03 confiança | 0,8206 | 0,8257 | 9,86% | 0,5515 |
| 04 limite de área | 0,8239 | 0,8278 | 10,61% | 0,5504 |
| 05 exceção exploratória | 0,8268 | 0,8278 | 10,61% | 0,5504 |

A versão 03 alterou três máscaras de validação. A 04 alterou apenas uma frente à referência. As previsões de validação da 05 são idênticas às da 04. Não há evidência suficiente para substituir a cápsula anterior. Os arquivos capsulas.csv e fixo.csv separam as medidas da cápsula das medidas intrarrenais.

## Revisão das pseudomáscaras

A revisão visual assistida por IA comparou 33 pares com a anotação 1 e mediu concordância com a anotação 2. Entre esses casos, 15 tinham mais de 25% do córtex fora da cápsula, nove apresentavam divergência entre anotadores, cinco entre professores, três exigiam inspeção de contorno e um tinha previsão cortical vazia. A triagem atribuiu uma categoria principal por imagem. Não se trata de confirmação clínica. As anotações originais foram preservadas.

A média de Dice cortical dos 33 casos foi de 0,3497 para 0,3988. Sete melhoraram, 26 mantiveram o valor e quatro alcançaram o limiar de 0,50 (casos 3, 22, 31 e 33). Na versão 04 houve duas novas quedas abaixo do limite. No caso de posição anterior 87, o contorno perdeu a porção inferior. Na posição anterior 105, o bloqueio de expansão excluiu 92,88% do córtex e a previsão ficou vazia. A exceção da versão 05 recuperou o último caso, com Dice de 0,6530. Na versão 05 há 29 casos do grupo inicial e um novo abaixo de 0,50. A média das 234 imagens passou de 0,6462 para 0,6529. São métricas de treino contra anotação manual. Os professores já viram estes exames durante o ajuste intrarrenal.

## Protocolo da perda

As rodadas 05 e 06 do filho usam a cápsula 04. Ambas começam dos mesmos pesos, com os professores nativos congelados, semente 42, AdamW, taxa de aprendizado 0,00002, lotes de até quatro, temperatura 2 e cinco épocas. A seleção usa a maior IoU média das três estruturas entre as épocas 1 e 5. As entradas e as predições dos professores foram conferidas em ambas. O controle usa Dice multiclasse mais 0,5 vezes a KL do consenso simples. O experimento soma 0,30 vezes a perda de Tversky do córtex, atribuindo 0,35 aos falsos positivos e 0,65 aos falsos negativos. A confiança da cápsula só participa da escolha do recorte.

Os arquivos epocas.csv e imagens.csv incluem a época zero. Dice Loss, Focal Loss, Boundary Loss e Tversky são calculadas no recorte condicionado à cápsula. A coluna combined é a soma das três primeiras para monitoramento. A perda otimizada está em train_objective. O Dice de segmentação, a IoU, a sensibilidade e a precisão são médias por imagem após restauração na grade completa. Precisão e sensibilidade com denominador zero recebem zero. Os tempos de treinamento do controle sofreram interferência de uso concorrente da GPU, sobretudo na quarta época. Não usar esses tempos para inferir o custo adicional da Tversky.

## Resultados da destilação

As duas rodadas atingiram a melhor IoU média na quinta época. O consenso dos professores nos recortes da cápsula 04 atingiu IoU média de 0,5677.

| Métrica | Controle 05 | Tversky cortical 06 |
|---|---:|---:|
| Dice médio | 0,6919 | 0,6898 |
| IoU média | 0,5512 | 0,5485 |
| Dice cortical | 0,6031 | 0,6001 |
| IoU cortical | 0,4437 | 0,4410 |
| Sensibilidade cortical | 70,91% | 70,92% |
| Precisão cortical | 56,43% | 56,02% |
| IoU medular | 0,5457 | 0,5440 |
| IoU do complexo ecogênico central | 0,6643 | 0,6605 |
| Dice Loss | 0,370481 | 0,371573 |
| Focal Loss | 0,267247 | 0,278550 |
| Boundary Loss | 0,002680 | 0,002728 |
| Tversky cortical | 0,416588 | 0,412013 |

Com a perda adicional, a variação da IoU média foi de −0,00270 (IC exploratório de 95% de −0,00441 a −0,00109). Para o córtex a variação foi de −0,00264 (IC de −0,00606 a +0,00028), com melhora em 19 de 50 imagens. A perda de Tversky diminuiu, mas houve queda de 0,41 ponto percentual na precisão e variação de apenas +0,01 ponto na sensibilidade. A maior IoU cortical da rodada 06 ocorreu na segunda época (0,4444), abaixo dos 0,4478 da referência anterior. Manter o filho 02 com a cápsula 02 como referência. Os pesos ativos não foram substituídos.
