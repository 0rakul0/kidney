# Destilação intrarrenal em resolução nativa

Resultados de validação nas mesmas 50 imagens de 40 exames, com a cápsula prevista fora da amostra. A referência para a comparação principal é a filha com Dice, ajustada sem professores.

| Modelo | Dice médio | IoU média | IoU do córtex | IoU da medula | IoU do CEC |
|---|---:|---:|---:|---:|---:|
| U-Net professora | 0,6207 | 0,4853 | 0,3853 | 0,4719 | 0,5987 |
| DeepLabV3 professora | 0,6415 | 0,5111 | 0,3859 | 0,5179 | 0,6295 |
| Consenso dos professores | 0,6464 | 0,5152 | 0,4042 | 0,5119 | 0,6293 |
| Filha inicial | 0,5794 | 0,4368 | 0,3582 | 0,4004 | 0,5516 |
| Filha com Dice | 0,6284 | 0,4894 | 0,4003 | 0,4909 | 0,5769 |
| Filha com Dice e destilação | 0,6292 | 0,4917 | 0,3995 | 0,4809 | 0,5947 |

## Diferença da filha destilada contra cada referência

Os intervalos de 95% usam 10.000 reamostragens pareadas por exame. Valores positivos favorecem a filha destilada.

| Referência | Diferença na IoU média | Intervalo de 95% | Imagens com melhora |
|---|---:|---:|---:|
| U-Net professora | 0,0064 | -0,0048 a 0,0172 | 27/50 |
| DeepLabV3 professora | -0,0194 | -0,0400 a 0,0038 | 20/50 |
| Consenso dos professores | -0,0235 | -0,0404 a -0,0054 | 15/50 |
| Filha inicial | 0,0549 | 0,0383 a 0,0733 | 42/50 |
| Filha com Dice | 0,0023 | -0,0060 a 0,0134 | 23/50 |
