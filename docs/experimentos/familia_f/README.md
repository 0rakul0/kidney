# Resultados da família F

A F5 obteve a maior IoU média da família F contra o consenso dos anotadores (52,25%). A F1 obteve a maior IoU cortical contra esse consenso (40,76%). A E4 manteve a melhor média entre as referências incluídas (54,30%). Recomendamos manter a E4 como referência e repetir F1 e F5 com mais épocas e sementes. O roteamento anatômico merece revisão antes de ampliar o modelo.

## Comparação de validação

Valores de segmentação em porcentagem. As três primeiras métricas usam os votos das 49 imagens com dois anotadores completos, de 39 exames. A1 usa todas as 50 imagens de validação, de 40 exames. A coluna de tempo é a mediana por recorte em milissegundos.

| Modelo | Época | Dice consenso | IoU consenso | IoU córtex consenso | IoU A1 | IoU córtex A1 | Milhões de parâmetros | ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 · U-Net original | 3 | 67,96 | 53,92 | 42,61 | 55,54 | 45,07 | 7,77 | 33,30 |
| E4 · U-Net com especialistas | 5 | 68,36 | 54,30 | 42,89 | 56,07 | 45,15 | 19,05 | 86,31 |
| F0 · SegFormer | 5 | 64,71 | 50,54 | 39,67 | 52,40 | 42,94 | 13,68 | 29,43 |
| F1 · HRNet W30 | 4 | 66,02 | 52,12 | 40,76 | 53,44 | 43,14 | 25,91 | 145,35 |
| F2 · ConvNeXt Tiny | 2 | 35,54 | 25,50 | 0,00 | 24,66 | 0,00 | 28,01 | 23,78 |
| F3 · Quatro vistas | 5 | 66,06 | 51,54 | 39,41 | 53,66 | 42,69 | 25,82 | 56,58 |
| F4 · Atenção cruzada | 4 | 65,91 | 51,56 | 39,54 | 53,51 | 42,75 | 25,88 | 47,17 |
| F5 · Mistura de especialistas | 5 | 66,63 | 52,25 | 40,39 | 54,29 | 43,77 | 30,68 | 57,33 |
| F6 · Restrições anatômicas | 5 | 66,39 | 51,92 | 40,37 | 54,08 | 43,69 | 30,68 | 52,07 |
| F2b · Rodada adicional | 5 | 65,92 | 51,47 | 40,64 | 53,17 | 43,73 | 28,01 | 15,63 |

## O que mudou entre as arquiteturas

- F0 usa SegFormer com MiT de quatro estágios e cabeça MLP. F1 combina as quatro saídas paralelas da HRNet. F2 projeta e combina os níveis do ConvNeXt com convoluções 1×1. Os três recebem recortes nativos.
- F3 reúne duas ConvNeXt independentes em 256 e 384, uma Swin Transformer em 512 e uma CNN na resolução original. As vistas reduzidas são geradas antes do preenchimento, alinhadas à grade nativa em 1/8 e concatenadas. A cabeça usa PixelShuffle para produzir os quatro logits por pixel.
- F4 acrescenta atenção cruzada de quatro cabeças. Em cada posição a consulta vem da CNN nativa e as chaves e valores vêm das quatro vistas alinhadas. O F1 de contornos corticais em A1 foi de 25,86%, o maior da série F. Usamos erosão 3×3 e tolerância euclidiana de dois pixels nativos.
- F5 adiciona quatro especialistas com roteamento espacial denso. Cada um produz quatro logits residuais e uma saída auxiliar supervisionada para sua estrutura ou para bordas. O custo auxiliar é 0,1 vezes a média de Dice Loss mais BCE. Todos os especialistas são calculados. A variação da IoU média contra o consenso em relação a F4 foi de +0,68 ponto percentual (IC 95% de −0,34 a +1,66). Contra F1 foi de +0,13 ponto (−1,47 a +1,93) e contra E4 foi de −2,05 pontos (−4,12 a +0,06).
- F6 mantém a rede de F5 e acrescenta 0,1 vezes a soma de duas penalidades. Uma limita massa de primeiro plano fora da cápsula prevista. A outra limita o CEC nos três pixels periféricos internos quando nenhum anotador disponível marca CEC. A IoU média contra o consenso caiu 0,32 ponto frente a F5 (−0,62 a −0,02). Nos 49 pares, o contato periférico do CEC sem apoio dos anotadores passou de 6 imagens para 5, enquanto a fração média da faixa afetada subiu de 0,091% para 0,106%. A evidência de benefício é inconsistente. A auditoria considera a máscara final e toda a cápsula prevista.
- F2 apresentou 18 atualizações puladas pelo escalonador de precisão na primeira época e IoU cortical zero em todas as épocas de treino. F0 teve uma atualização pulada. As demais execuções F não registraram pulos. Em F2b mudamos simultaneamente a faixa das entradas de [0,1] para [−1,1], a precisão de FP16 para BF16 e a taxa de aprendizado de 0,0003 para 0,0001. A recuperação não pode ser atribuída a uma mudança específica. Esta execução exploratória foi preservada separadamente.

## Especialização observada

Na F5 o peso médio do especialista de CEC foi 86,34% no próprio CEC, 66,63% na medula e 29,02% no córtex. Na medula, o especialista de medula recebeu apenas 14,14%. No córtex, o de córtex recebeu 22,58%. Os pesos variam por região, mas o roteamento ainda favorece o CEC. Os mapas foram interpolados e resumidos nas regiões de A1 dentro do recorte. Pesos não medem contribuição causal.

## Protocolo e limites

Os alunos F foram inicializados do zero. A U-Net e a DeepLab congeladas forneceram alvos de destilação, sem transferir blocos ou pesos para os alunos. A etapa anterior de cápsula continuou fornecendo recortes previstos fora da amostra. As 51 imagens reservadas ao teste ficaram de fora. O treino usou a média dos votos de dois anotadores em 225 imagens e somente A1 nas nove incompletas. Nos pixels de discordância cada classe votada recebe 0,5.

Todos os alunos F tiveram cinco épocas, semente 42, lotes de até dois, AdamW, decaimento 0,01 e norma de gradiente limitada a 1. O objetivo comum foi Dice probabilístico das três estruturas mais 0,5 × KL dos professores com temperatura 2. F5 e F6 incluem os termos adicionais descritos acima. Os controles E0 e E4 já tinham treinamento anterior e outros hiperparâmetros. As diferenças entre as séries incluem esses efeitos.

A época escolhida maximiza a IoU sem fundo contra A1 nas épocas 1 a 5. A época 0 mede a inicialização. O consenso de validação compara a máscara discreta à massa fracionária de votos. As médias dão o mesmo peso a cada imagem. Os intervalos usam 10 mil reamostragens pareadas por exame, com os pesos já selecionados, sem correção de múltiplas comparações. Este é um estudo exploratório de validação, com uma só semente e seleção na mesma amostra. Os tempos medem apenas o modelo intrarrenal em FP32, por imagem, com três aquecimentos e 50 recortes na RTX 3050. As diferenças de latência entre arquiteturas idênticas mostram variação de execução.

## Arquivos e reprodução

- comparacao.csv contém as referências A1_50, A1_49, A2_49, soft_49 e A2_cortex_50. diferencas.csv contém 2.970 comparações pareadas. Os valores de sobreposição nos CSVs são frações. Multiplique diferenças por 100 para obter pontos percentuais.
- epocas.csv, treino.csv e imagens.csv contêm 60 avaliações de modelo e época, com 14.820 linhas de imagem incluindo as referências repetidas. As colunas dice, focal e boundary representam perdas de validação. train_dice_loss, train_kl e train_objective registram o treino. Tversky, precisão, sensibilidade, perdas auxiliares e anatômicas foram preservadas quando aplicáveis.
- modelos.csv guarda custos e hashes. inferencia.csv permite comparar os tempos medidos novamente. bordas.csv, contato.csv, atencao.csv e roteador.csv possuem arquivos complementares por imagem. O pacote local contém identificadores de exame e os resultados dos dois controles. Os pacotes de pesos e máscaras incluem as oito execuções F. Cada PNG contém 0 fundo, 1 córtex, 2 medula e 3 CEC na dimensão original.
- Na raiz do projeto, use o Python da .venv com PyTorch 2.7.1, timm 1.0.27 e transformers 5.3.0. Os dados, recortes, professores e controles originais devem estar presentes. Para repetir em outra pasta, execute os comandos abaixo.

```powershell
./scripts/run_family_f.ps1 -Root results/family_f_02
.venv/Scripts/python.exe -m src.segmentation.experiments.train_family_f 2 --stabilize --root results/family_f_02
.venv/Scripts/python.exe -m src.segmentation.experiments.report_family_f --root results/family_f_02 --dest docs/experimentos/familia_f_02 --verify
.venv/Scripts/python.exe -m unittest discover -s tests -p test_family_f.py -v
```

Para a primeira série, a auditoria de contato usa os caminhos padrão em `python -m src.segmentation.experiments.audit_family_f`. O empacotamento original usa `python scripts/pack_family_f.py` com os registros locais e as versões do código preservadas em results/family_f_01/original.
