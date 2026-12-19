# G0 · Efeito de substituir a cápsula automática por cápsulas manuais

A substituição pela cápsula probabilística dos dois anotadores aumentou a IoU cortical em 6,66 pontos percentuais na F5 e 5,90 na F8. As duas redes melhoraram nas três sementes. A análise cruzada, que usa a cápsula de um anotador e a referência intrarrenal do outro, mostrou ganhos menores e ainda positivos. O resultado justifica testar melhorias na cápsula prevista, especialmente nos casos de cobertura baixa.

## Córtex · 50 imagens de 40 exames

Médias por imagem das três sementes. A referência intrarrenal é a média dos votos de A1 e A2 na resolução original. Valores em porcentagem, exceto o ganho em pontos percentuais. Intervalos de 95% pareados por exame.

| Modelo | Cápsula | Dice | IoU | Precisão | Sensibilidade | Ganho de IoU (IC 95%) |
|---|---|---:|---:|---:|---:|---:|
| F5 | Prevista | 57,96 | 42,10 | 61,51 | 59,65 | — |
| F5 | Apenas A1 | 64,37 | 48,41 | 68,82 | 64,00 | |
| F5 | Apenas A2 | 64,40 | 48,44 | 66,32 | 67,49 | |
| F5 | Votos 0 / 0,5 / 1 | 64,66 | 48,75 | 68,05 | 65,91 | +6,66 (4,35 a 9,66) |
| F8 | Prevista | 57,10 | 41,46 | 63,35 | 56,81 | — |
| F8 | Apenas A1 | 62,66 | 46,82 | 71,15 | 60,00 | |
| F8 | Apenas A2 | 63,36 | 47,46 | 68,79 | 64,01 | |
| F8 | Votos 0 / 0,5 / 1 | 63,24 | 47,36 | 70,15 | 62,35 | +5,90 (3,71 a 8,81) |

As diferenças usam os valores antes do arredondamento. Houve melhora em 45 das 50 imagens na F5 e 46 na F8, com queda em 5 e 4, respectivamente. A F5 ficou 1,40 ponto acima da F8 na condição probabilística (IC 95% de 0,07 a 2,66). A diferença entre os ganhos foi de 0,76 ponto (−0,01 a 1,58). Não há evidência clara de maior benefício da troca para uma das arquiteturas.

O F1 cortical de contorno, médio contra os dois leitores com tolerância de dois pixels nativos, passou de 26,57% para 32,64% na F5 e de 25,65% para 31,63% na F8. A proporção média do córtex comum aos leitores que a rede deixou de recuperar caiu de 25,68% para 17,70% e de 28,36% para 21,10%, respectivamente. Dos pixels corticais comuns antes fora da cápsula prevista, a F5 recuperou 37,68% e a F8 30,68%, agregando pixels e sementes. Nem toda a região liberada foi reconhecida como córtex.

## Todas as estruturas · 49 imagens de 39 exames

Uma imagem não tem CEC anotado por A2. Usamos os mesmos 49 pares completos dos estudos anteriores para comparar as três classes. A seguir, cada célula apresenta a IoU com cápsula automática e com cápsula manual probabilística, nessa ordem.

| Modelo | Córtex | Medula | CEC | Média sem fundo |
|---|---:|---:|---:|---:|
| F5 | 42,39 → 48,68% | 52,99 → 55,62% | 68,98 → 71,65% | 54,79 → 58,65% |
| F8 | 41,88 → 47,29% | 53,09 → 55,98% | 69,60 → 72,19% | 54,85 → 58,48% |

O Dice médio passou de 68,74% para 72,69% na F5 e de 68,64% para 72,40% na F8. Os ganhos de IoU média foram 3,87 pontos na F5 (IC 95% de 2,09 a 6,19) e 3,63 na F8 (1,90 a 5,87).

## Cobertura e análises de sensibilidade

A cobertura automática mede a fração da união das cápsulas de A1 e A2 contida na cápsula prevista. As 17 imagens de menor cobertura, entre 43,14% e 86,34%, tiveram ganhos médios de IoU cortical de 11,57 pontos na F5 e 10,25 na F8. Nas 16 imagens de maior cobertura, os ganhos foram de 4,28 e 3,29 pontos. Os casos V07, V30 e V22 apresentaram os maiores ganhos na média das redes. O atlas mostra todos os casos em ordem crescente de cobertura.

- Ao remover V31, V43, V47 e V50, com polígonos idênticos nos dois arquivos de anotação, os ganhos foram de 6,46 pontos na F5 e 5,85 na F8.
- Com cápsula de A1 contra referência A2 e vice-versa, em média, a IoU passou de 42,80% para 46,63% na F5 (ganho de 3,83 pontos, IC 95% de 1,55 a 6,69) e de 42,23% para 45,75% na F8 (3,52 pontos, 1,28 a 6,37). O controle dessa comparação usa a média das duas IoUs individuais, que difere da IoU contra votos.
- Usar a cápsula e a referência do mesmo leitor produziu 51,74% na F5 e 50,38% na F8. Como as máscaras internas são limitadas pela cápsula desse leitor, há dependência entre entrada e referência. Os resultados manuais são uma avaliação assistida e não estimam desempenho automático em produção.
- Mantendo a entrada probabilística e exigindo ambos os votos na saída, a IoU ficou em 48,79% e 47,38%. A precisão aumentou, mas a sensibilidade caiu nas duas redes. Esse controle adicional não requer outra inferência.

## Protocolo

Seis checkpoints congelados das sementes 42, 123 e 2026. F5 usa a repetição com parada antecipada da série F11–F14 e F8 usa a série F7–F10. A seleção anterior foi pela IoU média contra A1 na validação. Não houve novo ajuste de pesos ou uso das 51 imagens de teste.

As condições de entrada foram pred (cápsula prevista fora da amostra), A1 e A2 (cápsulas binárias individuais) e votes (média das duas máscaras de cápsula). Em votes, o recorte abrange a união. O canal renal recebe 0, 0,5 ou 1 e a imagem mascarada recebe a intensidade multiplicada por esse valor. As regiões com exatamente um voto permanecem disponíveis para previsão. A saída strict aplica a interseção ao resultado de votes. As redes foram treinadas com cápsulas binárias. O valor intermediário é uma intervenção experimental. A análise manual_mean calcula a média das métricas das duas entradas binárias separadas e não combina logits.

Todo recorte foi recalculado com a mesma função de limites, CLAHE e preenchimento do pipeline original. Os ramos multiescala internos foram preservados. A saída foi restaurada ao tamanho nativo antes de calcular métricas. As referências intrarrenais permaneceram fixas. As máscaras corticais, medulares e de CEC nunca foram canais de entrada. A mudança de cápsula afeta simultaneamente o recorte, o realce local, os canais de entrada e a restrição da saída. O ganho não pode ser atribuído exclusivamente a pixels antes bloqueados.

A IoU e o Dice contra os votos usam interseção fracionária da máscara discreta com a média das referências binárias. F1 de contorno usa a média dos resultados contra os dois leitores. Os intervalos usam 10.000 reamostragens por exame sobre as diferenças por imagem após média entre sementes. Resultados exploratórios condicionados aos pesos selecionados, sem correção por comparações múltiplas. Os desvios com sufixo _sd são desvios padrão amostrais entre as sementes. A latência mede apenas o modelo em FP32 na RTX 3050, com lote unitário e ordem rotativa.

## Arquivos e reprodução

- atlas.html permite trocar imagem e modelo. revisao.csv inclui nomes locais, cobertura e variação individual. Os códigos V01–V50 seguem a auditoria de concordância.
- resumo.csv, contrastes.csv e entre_modelos.csv incluem as estimativas pareadas. metricas.csv contém 13.410 comparações de classe por referência, caso, entrada e semente. sementes.csv e por_imagem.csv preservam as agregações. As proporções nos CSVs são frações.
- perdas.csv preserva Dice Loss, Focal Loss, Boundary Loss, soma e Tversky contra as referências individuais dentro do recorte de cada condição. O domínio da perda varia junto com a cápsula. Para comparar desempenho, priorizar as métricas de imagem completa. As perdas e máscaras do controle foram conferidas contra as execuções originais.
- espacial.csv e espacial_resumo.csv incluem entropia cortical, incerteza entre sementes, Brier e erros sobre a união das cápsulas manuais. capsulas.csv, cobertura.csv e recuperacao.csv detalham a cobertura e os pixels recuperados e perdidos. Os totais de recuperacao_resumo.csv somam imagens e sementes. inferencia.csv inclui tempo e memória por recorte.
- Foram salvas 1.500 máscaras PNG (0 fundo, 1 córtex, 2 medula, 3 CEC), incluindo a saída strict, e 1.200 mapas NPY de probabilidade cortical nos recortes nativos. geometria.csv registra as posições e hashes. Os pacotes contêm identificadores de exame e devem ficar sob controle de acesso.
- Na raiz do projeto, usar a .venv e os dados e pesos locais. Executar com Python -m, em ordem, src.segmentation.experiments.g0_manual, g0_measurements, g0_report e g0_atlas, com o mesmo prefixo para todos. O primeiro módulo impede sobrescrever checkpoints avaliados. Para repetir em pasta nova, definir OUT e DOC em g0_manual.py. O empacotamento da primeira série usa scripts/pack_g0.py.
