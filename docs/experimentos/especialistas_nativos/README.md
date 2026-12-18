# Segmentação intrarrenal em resolução nativa

A E4 obteve a maior IoU média na validação tanto pelo anotador 1 (A1) como pelo consenso. Na comparação com E0, o ganho foi de 0,53 ponto percentual em A1 (IC 95% de −0,42 a +1,38) e 0,38 ponto no consenso (−0,56 a +1,30). Os dois intervalos incluem zero. E4 é candidata à replicação. E0 continua sendo a opção mais econômica. Nenhum modelo em uso foi substituído.

## Resultados dos pesos selecionados

Dice e IoU são médias por imagem das três classes internas, sem fundo. A1 abrange 50 imagens de 40 exames. O consenso usa as 49 imagens de 39 exames com as três estruturas anotadas por ambos. Valores em porcentagem, exceto tempo, parâmetros e tamanho do arquivo.

| Modelo | Época | Dice A1 | IoU A1 | IoU córtex A1 | IoU consenso | IoU córtex consenso | Parâmetros (M) | MB | Mediana (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 U-Net original | 3 | 69,43 | 55,54 | 45,07 | 53,92 | 42,61 | 7,77 | 31,13 | 33,37 |
| E1 U-Net ampliada | 3 | 69,49 | 55,64 | 45,19 | 53,97 | 42,75 | 17,47 | 69,94 | 40,64 |
| E2 Média das escalas | 5 | 69,66 | 55,62 | 44,59 | 54,03 | 42,74 | 18,53 | 74,20 | 51,63 |
| E3 Atenção espacial | 5 | 69,69 | 55,68 | 44,54 | 54,05 | 42,70 | 18,55 | 74,30 | 52,71 |
| E4 Especialistas anatômicos | 5 | 69,97 | 56,07 | 45,15 | 54,30 | 42,89 | 19,05 | 76,31 | 59,97 |
| E5 Supervisão de bordas | 5 | 69,95 | 56,05 | 45,12 | 54,28 | 42,87 | 19,22 | 76,98 | 60,06 |

A E1 liderou em IoU cortical contra A1 por apenas 0,034 ponto sobre E4. Contra o consenso, a E4 liderou. A E4 recuperou 0,61 ponto de IoU cortical frente à E3 em A1. O ganho frente à E0 foi de apenas 0,09 ponto (IC 95% de −1,35 a +1,41). A média dos professores atingiu 56,77% de IoU global em A1.

A atenção da E4 atribuiu à visão nativa 29,10% do peso no córtex, 25,96% na medula e 21,85% no complexo ecogênico central (CEC). No CEC a visão de 256 recebeu o maior peso, 26,86%. São médias dos mapas interpolados na área de cada classe de A1 dentro do recorte. A distribuição varia com a anatomia. Uma ablação por escala seria necessária para medir a contribuição causal.

O F1 médio de contorno em A1 foi de 23,61% para E4 e 23,62% para E5. No córtex foi de 25,42% e 25,36%, respectivamente. A tarefa auxiliar trouxe pouca mudança. Usamos o contorno interno de um pixel por erosão 3×3, correspondência nas duas direções com tolerância euclidiana de dois pixels nativos e média harmônica de precisão e sensibilidade. Dois contornos vazios recebem 1 e apenas um vazio recebe 0. A tolerância em pixels pode representar distâncias físicas diferentes.

## Protocolo

- E0 reutiliza results/distill_native_07. E1–E5 foram treinadas independentemente em results/native_experts_01. A geometria dos recortes, anotações e tabelas de validação dos professores coincidiram por SHA-256. As 51 imagens reservadas para teste ficaram fora do experimento.
- Das 234 imagens de treino, 225 receberam a média das duas máscaras categóricas por pixel. Em caso de discordância cada classe votada recebe 0,5. Em nove casos incompletos de A2 foi usada a referência A1. Na validação probabilística, a máscara predita discreta é comparada à massa fracionária dos votos.
- Os recortes usam cápsulas previstas fora da amostra, de native_capsule_04. A saída volta ao tamanho original da imagem, com fundo fora da cápsula. E1 amplia os canais iniciais de 32 para 48 por duplicação e redistribuição dos pesos da aluna. E2 adiciona um codificador compartilhado para 256, 384, 512 e nativa com fusão por média. E3 aprende pesos por posição em escala 1/8. E4 soma três decodificadores residuais independentes aos logits de córtex, medula e CEC. E5 adiciona um decodificador de bordas somente no treino.
- Cinco épocas, semente 42, lotes de até quatro, AdamW com taxa 0,00002 e 0,0002 nos ramos novos. Objetivo de Dice probabilístico mais 0,5 × KL dos professores U-Net e DeepLab nativos, temperatura 2. E5 soma 0,1 × (Dice Loss + BCE) sobre a média das bordas por anotador. Focal Loss e Boundary Loss são métricas de validação separadas dessa tarefa auxiliar.
- Escolha pela maior IoU média em A1, incluindo a inicialização. E2–E5 atingiram seu melhor valor na última época. O orçamento curto e uma única semente limitam conclusões. Os intervalos vêm de 10.000 reamostragens pareadas por exame, condicionadas aos pesos escolhidos, sem correção para comparações múltiplas. A validação também serviu para seleção.
- A inferência foi repetida após recarregar cada modelo na RTX 3050, FP32, lote unitário, três aquecimentos e 50 recortes com sincronização CUDA. Mede o modelo intrarrenal sem leitura, cápsula ou reconstrução. Os tempos originais de treino e inferência variaram com a pressão de memória, principalmente em E1. Para comparar use inferencia.csv.

## Arquivos

- comparacao.csv reúne os melhores pesos por modelo sob A1_50, A1_49, A2_49, soft_49 e A2_cortex_50. A última referência inclui o caso com córtex válido e outras classes incompletas. Células vazias indicam métricas inaplicáveis.
- diferencas.csv contém 990 comparações com delta igual ao modelo menos o controle. Os valores estão em frações. Multiplique por 100 para obter pontos percentuais. Perdas menores são preferíveis.
- treino.csv, epocas.csv e imagens.csv preservam a inicialização e todas as épocas, com 8.892 registros de imagem incluindo referências repetidas. Em treino.csv, train_dice_loss é a perda supervisionada de treino. As colunas dice, focal e boundary são perdas de validação. train_edge_loss só se aplica a E5.
- modelos.csv registra parâmetros, tamanho decimal dos pesos, pico de memória alocada em MiB, tempos originais e hashes. anotacoes.csv descreve concordância. bordas.csv e atencao.csv também têm arquivos por imagem.
- Os 300 PNGs contêm índices de classe em tamanho original. Os códigos são 0 fundo, 1 córtex, 2 medula e 3 CEC. A extensão .png foi acrescentada ao nome original. Para inspeção visual aplique uma paleta.
- Para repetir em outra pasta na raiz do projeto, execute `./output/run_native_experts.ps1 -First 0 -Last 5 -Root results/native_experts_02`. O projeto precisa dos dados e pesos originais. Para reanalisar esta série use os módulos `src.segmentation.experiments.report_native_experts` e `src.segmentation.experiments.eval_native_experts` com Python -m. A função load em eval_native_experts reconstrói cada arquitetura pelo índice de 0 a 5. Os pacotes são locais e contêm identificadores de exame.
