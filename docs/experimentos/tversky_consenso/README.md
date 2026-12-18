# Consenso probabilístico e penalização de falsos negativos no córtex

## Desenho do experimento

A comparação principal usa a rodada 07, consenso probabilístico sem Tversky, como controle. Nas rodadas 09, 10 e 11, o peso da Tversky cortical permaneceu em 0,30. Os pares de pesos (falso positivo, falso negativo) foram (0,35, 0,65), (0,20, 0,80) e (0,05, 0,95). A soma dos pesos permanece em 1. Assim, aumentar a penalização dos falsos negativos também reduz a dos falsos positivos. A rodada 05, com o primeiro anotador, fornece uma comparação adicional.

O alvo cortical de cada pixel é a média dos dois votos binários. Quando só um anotador marcou córtex, o alvo vale 0,5. As 225 imagens de treino com duas anotações completas usam ambos os votos. As nove restantes usam apenas o anotador 1. A perda de Tversky é 1 − (TP + ε)/(TP + α FP + β FN + ε), com ε = 0,000001. TP, FP e FN são contagens fracionárias calculadas a partir da probabilidade de córtex da rede e do alvo humano. A função objetivo soma Dice multiclasse com alvos probabilísticos, 0,5 vezes a divergência KL para a média dos professores e 0,30 vezes a Tversky cortical. A temperatura da destilação é 2.

Todas as redes receberam recortes nativos da cápsula 04, prevista fora da amostra por exame. O preenchimento temporário não entra nas perdas. Os registros de entrada conferem as imagens, os recortes e os alvos contra a rodada 07. A U-Net aluna começa dos mesmos pesos nas condições de treino e os dois professores permanecem congelados. Os ajustes usaram 234 imagens de 190 exames, AdamW, taxa de aprendizado 0,00002, decaimento de pesos 0,00001, lotes de até quatro e semente 42. A equipe manteve as 51 imagens de teste separadas.

Cada rodada tem cinco épocas e uma medição inicial. A seleção usa a maior IoU média contra o primeiro anotador nas 50 imagens de validação de 40 exames para manter o critério histórico. As comparações com os dois anotadores completos usam as mesmas 49 imagens de 39 exames. A imagem sem anotação do CEC pelo segundo anotador entra apenas na análise cortical dele e na avaliação completa do primeiro anotador.

## Arquivos e convenções

- modelos.csv apresenta a época selecionada, as métricas de validação, os tempos e o consumo máximo de memória por condição. Os tempos de inferência medem a rede intrarrenal na RTX 3050.
- treino.csv registra a função objetivo e seus componentes em cada época. train_cortex_tversky usa os pesos e alvos de cada treinamento. Nos controles sem Tversky, é um indicador contra o primeiro anotador, sem participação no gradiente. A coluna cortex_tversky de validação usa β = 0,65 contra cada anotador em todas as condições para comparação direta.
- comparacao.csv, epocas.csv e imagens.csv detalham o desempenho por referência. A1_50 é a referência histórica. A1_49 e A2_49 avaliam as imagens com pares completos. A2_cortex_50 inclui as 50 imagens com córtex válido. soft_49 calcula a interseção da previsão discreta com os votos fracionários e a união correspondente. As mesmas imagens aparecem em várias referências.
- dice, focal e boundary são perdas no recorte. combined soma as três para monitoramento. Dice e IoU de segmentação consideram o quadro original após restaurar a previsão. A média intrarrenal atribui peso igual ao córtex, à medula e ao complexo ecogênico central. A precisão e a sensibilidade principais são médias por imagem.
- regioes_imagens.csv e regioes_epocas.csv contêm os resultados da reavaliação contra os votos dos dois anotadores nas 49 imagens completas. soft_tv_65, soft_tv_80 e soft_tv_95 aplicam as três perdas de Tversky aos mesmos pesos de cada época no recorte. Na grade inteira, both_recall mede a fração dos pixels marcados pelos dois anotadores recuperada pelo modelo. single_fraction mede a fração dos pixels com um só voto que o modelo inclui. outside_fraction mede a fração da previsão cortical sem voto humano. Esses três indicadores agregam pixels e dão mais peso às áreas maiores.
- diferencas.csv calcula modelo menos controle. p025 e p975 são limites exploratórios de 95% por 10.000 reamostragens pareadas dos exames, preservando o peso por imagem. increased conta imagens com valores maiores, inclusive para perdas. Os intervalos não incorporam a seleção da época, a comparação de múltiplas configurações nem variação entre sementes. A validação foi reutilizada.
- Os pesos por época ficam nas pastas results/distill_native_09, 10 e 11. O pacote de pesos inclui o melhor ponto de cada rodada e da rodada 07.

## Resultados para discussão

O consenso sem Tversky teve a maior IoU média e a maior IoU cortical. A terceira época foi a melhor nas quatro condições com consenso humano. Nas 50 imagens de validação contra o anotador 1, a maior penalização aumentou a cobertura cortical e reduziu a precisão.

| Condição | Dice médio | IoU média | IoU cortical | Sensibilidade cortical | Precisão cortical |
|---|---:|---:|---:|---:|---:|
| Consenso sem Tversky | 0,6943 | 0,5554 | 0,4507 | 65,65% | 61,77% |
| β = 0,65 | 0,6932 | 0,5538 | 0,4489 | 68,00% | 59,42% |
| β = 0,80 | 0,6921 | 0,5525 | 0,4461 | 69,83% | 57,54% |
| β = 0,95 | 0,6894 | 0,5493 | 0,4395 | 72,95% | 54,39% |

Frente ao controle probabilístico, os intervalos pareados de 95% das diferenças de IoU cortical incluíram zero para os três valores de β. Para β = 0,65, a variação foi de −0,00178 (−0,00740 a +0,00392). O ganho de sensibilidade foi de 2,36 pontos percentuais e a queda da precisão foi de 2,35 pontos. As diferenças usam os valores sem arredondamento. Essa configuração teve a menor perda observada de IoU entre os modelos com a penalização adicional.

Nas mesmas 49 imagens completas, a IoU média contra o segundo anotador foi de 0,5240 sem Tversky e de 0,5217, 0,5208 e 0,5175 em ordem crescente de β. Contra o alvo probabilístico, os valores correspondentes foram 0,5392, 0,5375, 0,5367 e 0,5336.

| Condição | Cobertura dos pixels com dois votos | Cobertura dos pixels com um voto | Parcela da previsão sem voto |
|---|---:|---:|---:|
| Consenso sem Tversky | 68,87% | 37,53% | 25,01% |
| β = 0,65 | 70,93% | 40,73% | 27,28% |
| β = 0,80 | 72,66% | 42,94% | 28,94% |
| β = 0,95 | 75,29% | 46,59% | 31,93% |

O aumento da cobertura inclui pixels marcados pelos dois anotadores e também aumenta a proporção da previsão que nenhum deles marcou como córtex. Para priorizar a IoU, a recomendação experimental é manter o consenso probabilístico sem Tversky como referência e repetir o controle e β = 0,65 com outras sementes antes de fazer uma troca. Nenhum modelo ativo foi substituído.
