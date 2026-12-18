# Destilação intrarrenal em resolução nativa

Resultados de validação nas mesmas 50 imagens de 40 exames, com a cápsula prevista fora da amostra. A referência para a comparação principal é a filha com Dice, ajustada sem professores.

| Modelo | Dice médio | IoU média | IoU do córtex | IoU da medula | IoU do CEC |
|---|---:|---:|---:|---:|---:|
| U-Net professora | 0,5948 | 0,4525 | 0,3721 | 0,4369 | 0,5485 |
| DeepLabV3 professora | 0,5918 | 0,4510 | 0,3445 | 0,4634 | 0,5450 |
| Consenso dos professores | 0,6089 | 0,4701 | 0,3683 | 0,4677 | 0,5744 |
| Filha inicial | 0,5794 | 0,4368 | 0,3582 | 0,4004 | 0,5516 |
| Filha com Dice | 0,6284 | 0,4894 | 0,4003 | 0,4909 | 0,5769 |
| Filha com Dice e destilação | 0,6239 | 0,4847 | 0,3881 | 0,4775 | 0,5886 |

## Diferença da filha destilada contra cada referência

Os intervalos de 95% usam 10.000 reamostragens pareadas por exame. Valores positivos favorecem a filha destilada.

| Referência | Diferença na IoU média | Intervalo de 95% | Imagens com melhora |
|---|---:|---:|---:|
| U-Net professora | 0,0322 | 0,0208 a 0,0453 | 38/50 |
| DeepLabV3 professora | 0,0338 | 0,0140 a 0,0559 | 34/50 |
| Consenso dos professores | 0,0146 | -0,0009 a 0,0319 | 30/50 |
| Filha inicial | 0,0480 | 0,0316 a 0,0660 | 43/50 |
| Filha com Dice | -0,0046 | -0,0148 a 0,0085 | 16/50 |
