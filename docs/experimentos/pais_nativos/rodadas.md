# Efeito do ajuste nativo dos professores

A validação reúne 50 imagens de 40 exames. As duas rodadas de destilação usam os mesmos recortes nativos e os mesmos pesos iniciais da filha. A diferença é o ajuste dos professores antes da segunda rodada.

## IoU média

| Comparação | Referência | Atual | Diferença | Intervalo de 95% | Melhoras |
|---|---:|---:|---:|---:|---:|
| U-Net professora | 0,4525 | 0,4853 | 0,0328 | 0,0162 a 0,0521 | 35/50 |
| DeepLabV3 professora | 0,4510 | 0,5111 | 0,0601 | 0,0442 a 0,0767 | 41/50 |
| Média dos professores | 0,4701 | 0,5152 | 0,0450 | 0,0314 a 0,0595 | 35/50 |
| Filha com destilação | 0,4847 | 0,4917 | 0,0070 | -0,0007 a 0,0149 | 32/50 |
| Filha contra ajuste só com Dice | 0,4894 | 0,4917 | 0,0023 | -0,0060 a 0,0134 | 23/50 |
| Filha contra ponto de partida | 0,4368 | 0,4917 | 0,0549 | 0,0383 a 0,0733 | 42/50 |
| Filha contra consenso atual | 0,5152 | 0,4917 | -0,0235 | -0,0404 a -0,0054 | 15/50 |

## Dice médio

| Comparação | Referência | Atual | Diferença | Intervalo de 95% | Melhoras |
|---|---:|---:|---:|---:|---:|
| U-Net professora | 0,5948 | 0,6207 | 0,0259 | 0,0102 a 0,0440 | 36/50 |
| DeepLabV3 professora | 0,5918 | 0,6415 | 0,0497 | 0,0338 a 0,0653 | 40/50 |
| Média dos professores | 0,6089 | 0,6464 | 0,0375 | 0,0249 a 0,0502 | 36/50 |
| Filha com destilação | 0,6239 | 0,6292 | 0,0053 | -0,0023 a 0,0129 | 30/50 |
| Filha contra ajuste só com Dice | 0,6284 | 0,6292 | 0,0008 | -0,0074 a 0,0121 | 22/50 |
| Filha contra ponto de partida | 0,5794 | 0,6292 | 0,0497 | 0,0342 a 0,0668 | 42/50 |
| Filha contra consenso atual | 0,6464 | 0,6292 | -0,0172 | -0,0343 a 0,0012 | 16/50 |

## IoU do córtex

| Comparação | Referência | Atual | Diferença | Intervalo de 95% | Melhoras |
|---|---:|---:|---:|---:|---:|
| U-Net professora | 0,3721 | 0,3853 | 0,0132 | -0,0142 a 0,0430 | 28/50 |
| DeepLabV3 professora | 0,3445 | 0,3859 | 0,0413 | 0,0197 a 0,0606 | 36/50 |
| Média dos professores | 0,3683 | 0,4042 | 0,0359 | 0,0192 a 0,0527 | 34/50 |
| Filha com destilação | 0,3881 | 0,3995 | 0,0113 | -0,0003 a 0,0224 | 29/50 |
| Filha contra ajuste só com Dice | 0,4003 | 0,3995 | -0,0008 | -0,0099 a 0,0096 | 22/50 |
| Filha contra ponto de partida | 0,3582 | 0,3995 | 0,0413 | 0,0269 a 0,0587 | 37/50 |
| Filha contra consenso atual | 0,4042 | 0,3995 | -0,0047 | -0,0215 a 0,0148 | 18/50 |

## IoU da medula

| Comparação | Referência | Atual | Diferença | Intervalo de 95% | Melhoras |
|---|---:|---:|---:|---:|---:|
| U-Net professora | 0,4369 | 0,4719 | 0,0350 | 0,0091 a 0,0648 | 33/50 |
| DeepLabV3 professora | 0,4634 | 0,5179 | 0,0545 | 0,0264 a 0,0843 | 37/50 |
| Média dos professores | 0,4677 | 0,5119 | 0,0442 | 0,0211 a 0,0689 | 35/50 |
| Filha com destilação | 0,4775 | 0,4809 | 0,0035 | -0,0133 a 0,0185 | 27/50 |
| Filha contra ajuste só com Dice | 0,4909 | 0,4809 | -0,0100 | -0,0242 a 0,0079 | 19/50 |
| Filha contra ponto de partida | 0,4004 | 0,4809 | 0,0805 | 0,0525 a 0,1136 | 40/50 |
| Filha contra consenso atual | 0,5119 | 0,4809 | -0,0310 | -0,0530 a -0,0048 | 15/50 |

## IoU do CEC

| Comparação | Referência | Atual | Diferença | Intervalo de 95% | Melhoras |
|---|---:|---:|---:|---:|---:|
| U-Net professora | 0,5485 | 0,5987 | 0,0502 | 0,0297 a 0,0691 | 35/50 |
| DeepLabV3 professora | 0,5450 | 0,6295 | 0,0846 | 0,0612 a 0,1113 | 41/50 |
| Média dos professores | 0,5744 | 0,6293 | 0,0549 | 0,0370 a 0,0748 | 37/50 |
| Filha com destilação | 0,5886 | 0,5947 | 0,0061 | -0,0028 a 0,0157 | 25/50 |
| Filha contra ajuste só com Dice | 0,5769 | 0,5947 | 0,0178 | 0,0091 a 0,0277 | 34/50 |
| Filha contra ponto de partida | 0,5516 | 0,5947 | 0,0430 | 0,0227 a 0,0634 | 37/50 |
| Filha contra consenso atual | 0,6293 | 0,5947 | -0,0347 | -0,0602 a -0,0092 | 11/50 |

As primeiras quatro linhas comparam as duas rodadas. As demais usam como referência, respectivamente, a filha com ajuste supervisionado, a filha antes de qualquer ajuste nativo e o consenso atual. Os intervalos são exploratórios e as diferenças usam valores sem arredondamento.
