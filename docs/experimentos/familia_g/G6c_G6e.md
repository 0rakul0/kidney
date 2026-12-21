# G6c–G6e — MoE anatômico cooperativo

## Hipótese

O rim é tridimensional, mas a ultrassonografia disponível é um corte 2D.
Não se conhece a pose 3D real a partir de uma única imagem. O guia
combina a geometria observada (eixos PCA sem sinal, anisotropia, distância
à borda, distância ao centro), características visuais e o Multi-Atlas
local existente (k=3, deformável, suporte espacial). A finalidade é
representar relações espaciais plausíveis e condicionadas ao corte,
não impor regiões concêntricas, posições fixas ou reconstruir o rim 3D.

## Ablações

| Modelo | Alteração |
| --- | --- |
| G3b-F8 | Controle congelado; atlas orienta o roteador |
| G6c | Cada especialista recebe contexto espacial e uma memória global compartilhada com quatro tokens anatômicos e um visual |
| G6d | G6c mais atenção entre especialistas, local por célula e global entre evidências agregadas; exclui autoatenção do bloco de comunicação |
| G6e | G6d mais refinamento conjunto na resolução nativa, condicionado às probabilidades, entropia, imagem e guia |

O contexto usa as características visuais originais do G3b e a geometria
do corte. Os adaptadores consultam as predições dos especialistas
congelados. A memória e a atenção são aprendidas; não são rótulos
anatômicos. O ajuste dos logits é residual, limitado a +/-2 por classe
nos especialistas e +/-1 adicional no refinamento, com inicialização
de saída nula. A cápsula prevista continua sendo a região permitida:
não há expansão cortical externa nesta etapa. A orientação anatômica
é adaptativa em 2D, sem supervisão explícita do plano do transdutor.
Os pesos de atenção permitem inspeção, mas não são prova de causalidade
ou de correção anatômica.

## Treinamento

Mesma partição anterior (234 treino, 50 validação, teste não utilizado).
Mantém o cache verificado do Multi-Atlas e a supervisão por dois
anotadores, com fallback A1 nos pares incompletos. Backbone e pesos
originais G3b-F8 ficam congelados em eval; apenas adaptadores são
treinados. A extração de características usa hooks restritos a uma
chamada, não adequada para inferências concorrentes sobre a mesma
instância. Não há cache adicional de características em disco.
Treino FP32, batch 1, AdamW lr 5e-4, weight decay 0,01, até 12 épocas,
paciência 4 e delta 0,001. Horizontal flip sincronizado.
Perda: Dice suave + 0,1 perda auxiliar dos especialistas + 0,01
regularização L1 das correções dos logits. Seleção por IoU média A1
na validação, incluindo época 0 (G3b exato). A seleção garante somente
que a métrica A1 usada para escolher pesos não seja inferior ao
controle naquela validação; não garante melhoria por classe,
contra A2/consenso ou em exames novos.

As três ablações são treinadas separadamente a partir do mesmo
checkpoint G3b da respectiva semente. A comparação testa módulos de
adaptação com backbone congelado, não retreinamento integral nem
predições intrarrenais OOF para a entrada dos adaptadores de treino.
A mesma validação já orientou experimentos anteriores: resultados
exploratórios, condicionais aos pesos selecionados. Não usar o teste
para ajustar variantes, perdas ou limiares. O G7 já congelado não é
alterado por este experimento; caso seu teste tenha sido aberto,
uma nova coorte independente será necessária para avaliação final
das novas variantes.

## Execução

```powershell
git pull --ff-only origin main
.venv\Scripts\python.exe -m pytest tests/test_cooperative_moe.py -v
.venv\Scripts\python.exe -m src.segmentation.experiments.g6c_g6e_train --variant G6c
```

Primeiro verificar G6c na semente 42. Depois, sem repetir a execução
concluída:

```powershell
.venv\Scripts\python.exe -m src.segmentation.experiments.g6c_g6e_train
.venv\Scripts\python.exe -m src.segmentation.experiments.g6c_g6e_train --all-seeds
```

Sem argumentos, treina G6c, G6d e G6e na semente 42. Com --all-seeds,
executa 42, 123 e 2026. Repetir o comando retoma a última época
completa. Se a exportação foi interrompida, preservar/renomear
exports.building antes de repetir. Não modificar protocolos de runs
concluídos. Reutiliza os melhores pesos e as máscaras originais;
nenhuma duplicação dos checkpoints completos do G3b.

## Saídas

results/family_g_07/{G6c,G6d,G6e}_s{seed}/:
protocol.json, resume.pth, best_adapter.pth, summary.json, history.csv,
metrics.csv, val/reader2/soft por época, complete.json.
A subpasta exports/ contém máscaras, painéis de comparação,
changes.csv (adições e remoções por estrutura em relação ao G3b)
e communication.csv (G6d/G6e: atenção local/global por par de
especialistas). Relatório consolidado em
report_G6c_G6d_G6e_42_123_2026/ com summary.csv, contrasts.csv e
protocol.json (10.000 reamostragens por exame, média das sementes).
Relatórios de subconjuntos têm nomes distintos.

## Verificação

Sete testes sintéticos em CPU verificam inicialização identidade,
gradientes, limites das correções, máscara vazia, reflexão da
geometria, troca de mensagens sem autoatenção e wrapper congelado
com remoção dos hooks. O runner foi compilado sintaticamente.
O treino integrado em CUDA e o ganho real nas imagens clínicas
ainda não foram verificados. Nenhum resultado de teste foi gerado.
