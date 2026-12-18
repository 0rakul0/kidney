# Segmentação intrarrenal com a U-Net destilada

## Comparação das funções de perda

A seleção de época usa a maior IoU média na validação. A diferença é o resultado da variante menos o da aluna original. Os intervalos são exploratórios.

| Ajuste | Época | Dice médio | IoU média | Diferença de IoU | Intervalo de 95% | Imagens com melhora |
|---|---:|---:|---:|---:|---:|---:|
| Aluna original | – | 0,7436 | 0,6082 | 0,0000 | 0,0000 a 0,0000 | 0/50 |
| Dice Loss | 5 | 0,7306 | 0,5938 | -0,0144 | -0,0261 a -0,0030 | 15/50 |
| Focal Loss | 5 | 0,7217 | 0,5838 | -0,0244 | -0,0379 a -0,0107 | 16/50 |
| Boundary Loss | 5 | 0,7226 | 0,5789 | -0,0293 | -0,0395 a -0,0183 | 7/50 |
| Soma das três perdas | 5 | 0,7275 | 0,5905 | -0,0177 | -0,0299 a -0,0051 | 15/50 |

## Resultados por estrutura

| Condição | Dice do córtex | IoU do córtex | Dice da medula | IoU da medula | Dice do CEC | IoU do CEC | IoU média |
|---|---:|---:|---:|---:|---:|---:|---:|
| Aluna original | 0,6686 | 0,5135 | 0,7415 | 0,6006 | 0,8208 | 0,7104 | 0,6082 |
| Espelhamento na inferência | 0,6667 | 0,5109 | 0,7308 | 0,5883 | 0,8161 | 0,7045 | 0,6012 |
| Contorno manual | 0,7263 | 0,5837 | 0,7481 | 0,6113 | 0,8286 | 0,7197 | 0,6382 |
| Dice Loss | 0,6618 | 0,5055 | 0,7161 | 0,5745 | 0,8139 | 0,7012 | 0,5938 |
| Focal Loss | 0,6487 | 0,4903 | 0,6995 | 0,5550 | 0,8170 | 0,7060 | 0,5838 |
| Boundary Loss | 0,6633 | 0,5065 | 0,7303 | 0,5861 | 0,7741 | 0,6439 | 0,5789 |
| Soma das três perdas | 0,6555 | 0,4988 | 0,7083 | 0,5644 | 0,8185 | 0,7083 | 0,5905 |
| Inferência a 512 px | 0,5456 | 0,3902 | 0,4959 | 0,3443 | 0,6832 | 0,5353 | 0,4233 |

## Valores das perdas na validação

Todos os modelos receberam as mesmas três avaliações de perda, inclusive quando o ajuste usou apenas uma delas. As escalas diferem. Um valor menor de Boundary Loss que de Dice Loss não indica superioridade.

| Ajuste | Dice Loss | Focal Loss | Boundary Loss | Soma |
|---|---:|---:|---:|---:|
| Aluna original | 0,3677 | 0,2323 | 0,0038 | 0,6038 |
| Dice Loss | 0,3636 | 0,2978 | 0,0032 | 0,6646 |
| Focal Loss | 0,4634 | 0,1636 | 0,0050 | 0,6320 |
| Boundary Loss | 0,3686 | 0,2998 | 0,0027 | 0,6711 |
| Soma das três perdas | 0,3860 | 0,2308 | 0,0034 | 0,6202 |
