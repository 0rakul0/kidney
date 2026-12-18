# Resolução e segmentação intrarrenal

A comparação usa 50 imagens de validação de 40 exames. A época zero representa a aluna antes do ajuste na resolução indicada. A escolha entre as épocas 1 e 5 usa a maior IoU média.

| Resolução | Época | IoU inicial | IoU ajustada | Dice médio | IoU córtex | IoU medula | IoU CEC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2 | 0,4934 | 0,5007 | 0,6321 | 0,3920 | 0,4966 | 0,6136 |
| 384 | 3 | 0,4551 | 0,4952 | 0,6311 | 0,4012 | 0,4874 | 0,5970 |
| 512 | 3 | 0,3784 | 0,4814 | 0,6202 | 0,3908 | 0,4780 | 0,5753 |
| Nativa | 5 | 0,4368 | 0,4894 | 0,6284 | 0,4003 | 0,4909 | 0,5769 |

## Diferença de IoU em relação ao ajuste a 256 pixels

| Resolução | Diferença | Intervalo de 95% | Imagens com melhora | Treino (s) | Pico de VRAM (MiB) | Inferência mediana (ms) | P90 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256 | Referência | – | – | 76,23 | 492,79 | 9,24 | 12,07 |
| 384 | -0,0055 | -0,0240 a 0,0119 | 22/50 | 174,37 | 998,77 | 17,09 | 17,71 |
| 512 | -0,0194 | -0,0491 a 0,0058 | 19/50 | 340,89 | 1666,96 | 28,73 | 28,94 |
| Nativa | -0,0114 | -0,0287 a 0,0074 | 20/50 | 336,38 | 3456,40 | 21,74 | 36,46 |

## Perdas de validação na época selecionada

| Resolução | Dice Loss | Focal Loss | Boundary Loss | Soma |
|---|---:|---:|---:|---:|
| 256 | 0,437221 | 0,303036 | 0,005534 | 0,745791 |
| 384 | 0,428524 | 0,335976 | 0,004715 | 0,769215 |
| 512 | 0,434862 | 0,356981 | 0,004777 | 0,796619 |
| Nativa | 0,408327 | 0,380903 | 0,003205 | 0,792435 |

Apenas a Dice Loss orientou o ajuste de pesos. Os demais valores são avaliações auxiliares na mesma previsão. Resoluções diferentes alteram a discretização das máscaras. A comparação principal é a IoU na imagem completa.
