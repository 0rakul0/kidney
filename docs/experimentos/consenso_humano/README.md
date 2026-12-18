# Consenso humano na segmentação intrarrenal em resolução nativa

## Desenho experimental

A pergunta é se a U-Net aluna melhora quando a supervisão humana considera os dois anotadores. O controle é a rodada 05 com o anotador 1. As rodadas 07 e 08 mantêm a cápsula 04, os recortes nativos previstos fora da amostra por exame, os professores U-Net e DeepLabV3 da rodada native_parents_01 e a inicialização do controle. A equipe preservou as anotações originais e os modelos ativos. Nenhuma imagem de teste entrou nestes ajustes ou avaliações.

A equipe usou as mesmas 234 imagens de treino (190 exames) e 50 de validação (40 exames). A reconstrução aplica a cápsula de cada anotador e, em caso de sobreposição, a ordem de precedência CEC, medula e córtex. O treino restringe os alvos ao contorno renal previsto. As métricas de segmentação usam a imagem inteira, mantendo erros da cápsula. A resolução permanece nativa, com preenchimento temporário para agrupar recortes. Não há redimensionamento das imagens de entrada.

O anotador 2 tinha oito imagens de treino sem córtex e medula e uma sem CEC. Por decisão metodológica, a supervisão humana usa apenas o anotador 1 em toda a imagem nesses nove casos. As demais 225 têm duas anotações completas. Entre 19.152.738 pixels dentro das cápsulas previstas dessas imagens, 4.766.802 tiveram classes diferentes (24,89%). A concordância média Dice entre anotadores na grade inteira foi 0,5989 para córtex, 0,6933 para medula e 0,8463 para CEC.

## Funções de perda

- Rodada 05, controle histórico. A parcela supervisionada usa Dice com a classe indicada pelo anotador 1.
- Rodada 07, consenso probabilístico. Cada anotador tem um voto por pixel. Classes iguais recebem probabilidade 1. Classes diferentes recebem 0,5 cada, inclusive quando uma delas é o fundo. O Dice usa essas probabilidades no numerador e denominador antes de agregar as três estruturas.
- Rodada 08, concordância estrita. A parcela de Dice ignora os pixels com discordância. Nas nove imagens incompletas, o anotador 1 ainda fornece supervisão integral.
- Em todas as condições, a função objetivo soma o Dice supervisionado e 0,5 vezes a divergência KL para o consenso dos professores, com temperatura 2. Essa parcela continua ativa nos pixels em disputa. O preenchimento não participa de nenhuma perda.

Os ajustes usaram cinco épocas, AdamW, taxa de aprendizado 0,00002, decaimento de pesos 0,00001, semente 42 e lotes de até quatro imagens. A seleção anterior permanece a mesma, pela maior IoU média contra o anotador 1 nas 50 imagens entre as épocas 1 e 5. Essa escolha privilegia a compatibilidade histórica e pode favorecer o primeiro anotador. Os pesos da época zero e de cada época das novas rodadas estão em results/distill_native_07 e results/distill_native_08. O pacote de pesos guarda as melhores versões.

## Como ler os arquivos

- comparacao.csv traz os melhores pesos de cada condição. As rodadas 02 (aluna fixa), 05 e 06 (Tversky) foram reavaliadas nos mesmos recortes da cápsula 04. A aluna 02 com cápsula 02, que obteve 0,5516, é uma referência histórica com recortes diferentes.
- A1_50 é a avaliação histórica. A1_49 e A2_49 usam as mesmas 49 imagens de 39 exames com duas anotações completas. A2_cortex_50 inclui também a imagem sem CEC que tem córtex válido. soft_49 compara a classe prevista com o alvo probabilístico. Para cada estrutura, a interseção é a soma dos votos fracionários nos pixels previstos, e a união é a soma das áreas menos a interseção. Essa IoU não é a média aritmética das IoUs dos anotadores.
- epocas.csv e imagens.csv preservam as avaliações por época e por caso. Cada imagem pode aparecer em várias referências. treino.csv inclui as curvas das rodadas 05 a 08. As colunas dice, focal, boundary e cortex_tversky são perdas de validação nos recortes. combined soma as três primeiras. train_objective é a perda otimizada. train_cortex_tversky é apenas um indicador contra o anotador 1 nas novas rodadas. As perdas contra cada anotador usam os respectivos alvos discretos.
- diferencas.csv usa a diferença do modelo indicado menos o controle da linha. p025 e p975 delimitam o intervalo exploratório de 95% por 10.000 reamostragens pareadas dos exames, com peso por imagem. increased conta imagens com aumento da métrica, que para perdas pode significar piora. Os intervalos não incluem a variabilidade entre sementes ou a seleção de época. A validação foi reutilizada em experimentos anteriores.
- anotacoes.csv resume a concordância humana. O arquivo annotations.csv de cada nova rodada contém os identificadores, as classes ausentes, os hashes e a fração de discordância de cada imagem. O código 1 indica córtex, 2 medula e 3 CEC. Em casos sem par, zero pixels disputados corresponde à regra de retorno ao primeiro anotador.
## Resultados de validação

| Supervisão humana | Época | Dice médio | IoU média | IoU córtex | Precisão cortical | Sensibilidade cortical |
|---|---:|---:|---:|---:|---:|---:|
| Anotador 1 | 5 | 0,6919 | 0,5512 | 0,4437 | 56,43% | 70,91% |
| Votos probabilísticos | 3 | 0,6943 | 0,5554 | 0,4507 | 61,77% | 65,65% |
| Concordância estrita | 3 | 0,6902 | 0,5522 | 0,4432 | 63,80% | 62,62% |

A tabela usa o anotador 1 nas 50 imagens de validação. A rodada probabilística melhorou a IoU média em 29 imagens e a IoU cortical em 31. A variação média foi de +0,00418 (IC exploratório de 95% de −0,00673 a +0,01553) e de +0,00699 no córtex (−0,01094 a +0,02469). Os dois intervalos incluem zero. A precisão cortical subiu 5,34 pontos percentuais, enquanto a sensibilidade caiu 5,27 pontos. A aluna acertou uma parcela maior dos pixels que marcou como córtex e deixou de identificar uma parcela maior da referência cortical.

| Referência nas mesmas 49 imagens | Controle | Probabilístico | Concordância estrita |
|---|---:|---:|---:|
| IoU média contra anotador 1 | 0,5547 | 0,5594 | 0,5565 |
| IoU média contra anotador 2 | 0,5135 | 0,5240 | 0,5236 |
| IoU média contra votos fracionários | 0,5330 | 0,5392 | 0,5373 |

Contra o anotador 2, a precisão cortical foi de 52,52% para 57,97% e a sensibilidade de 64,26% para 60,51% com os votos probabilísticos. A diferença média de IoU contra os votos fracionários foi de +0,00627 (−0,00464 a +0,01662). Os resultados recomendam testar a estabilidade entre sementes e verificar a perda de cobertura cortical antes de trocar os pesos de referência.

| Perdas contra o anotador 1 | Dice Loss | Focal Loss | Boundary Loss | Tversky cortical |
|---|---:|---:|---:|---:|
| Controle | 0,370481 | 0,267247 | 0,002680 | 0,416588 |
| Probabilístico | 0,396444 | 0,245666 | 0,003310 | 0,448564 |
| Concordância estrita | 0,400054 | 0,249678 | 0,003233 | 0,458150 |

As perdas usam as probabilidades da rede no recorte, enquanto o Dice de segmentação compara a classe mais provável na grade inteira. A inferência mediana da rede intrarrenal foi de 20,01 ms na rodada 07 e 20,07 ms na 08 na RTX 3050. Esses tempos não incluem a etapa da cápsula.

