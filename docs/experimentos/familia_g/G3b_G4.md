# G3b e G4 — aprendizado com Multi-Atlas

Extensão isolada dos experimentos F5/F8. Os scripts, checkpoints e resultados de F, G1, G1b, G2b e G3 permanecem intactos. Não há promoção automática para a aplicação.

## Execução (PowerShell, raiz do projeto)

```powershell
git pull --ff-only origin main
.venv\Scripts\python.exe -m pytest tests/test_anatomical_fusion.py -v
.venv\Scripts\python.exe -m src.segmentation.experiments.g3b_g4_train
.venv\Scripts\python.exe -m src.segmentation.experiments.report_g3b_g4
```

Sem argumentos, o treino executa G3b e G4 derivados da F8, semente 42, k=3, registro deformável e alpha=0.5. Para as três sementes:

```powershell
.venv\Scripts\python.exe -m src.segmentation.experiments.g3b_g4_train --all-seeds
.venv\Scripts\python.exe -m src.segmentation.experiments.report_g3b_g4
```

Para a F5, acrescentar --arm 5 aos dois comandos. Para rodar somente um modelo, usar --variant G3b ou --variant G4 no treino. --alpha 0 desativa o prior aditivo do roteador (G4 ainda aprende a fusão). --k e --affine-only permitem ablações, mantendo a configuração correspondente no relatório. Resultados concluídos são pulados após conferir o checkpoint e o protocolo; uma execução interrompida não é retomada automaticamente. Use --root com uma pasta nova para repetir sem sobrescrever.

## Arquiteturas

- G3b: F5/F8 originais com viés probabilístico no roteador, agora treinados com o Multi-Atlas local do G1b. Mesmo número de parâmetros da família F.
- G4: G3b mais codificador anatômico convolucional independente (7 -> 16 -> 32 -> 64 canais), atenção espacial condicionada pelas características visuais e projeção residual 64 -> 128, em resolução 1/8. A fusão ocorre após a atenção multiescala e antes do decodificador, roteador e especialistas. A projeção começa em zero; na ausência de suporte anatômico, a contribuição é zero. Nenhuma classe é imposta como máscara rígida. A rede original conserva suas três entradas, quatro escalas, especialistas e resolução nativa. As sete entradas do ramo são probabilidades de córtex, medula, CEC, interfaces, suporte, distância interna até a cápsula e distância relativa ao centroide. Distâncias adimensionais, não espessuras clínicas. O suporte não é uma probabilidade calibrada.

Ambas preservam a inicialização aleatória e o objetivo de F5/F8: Dice probabilístico humano + 0,5 KL com professores congelados + 0,1 perda auxiliar dos especialistas, e, na F8, 0,1 supervisão do roteador. AdamW 0,0003, decaimento 0,01, lote até dois, precisão mista, 30 épocas no máximo, paciência cinco, delta 0,001. A melhor época continua selecionada por IoU média em A1. Os resultados contra o consenso são medidos na mesma validação, não em teste independente.

## Independência e reprodutibilidade

A biblioteca usa exclusivamente as 234 imagens de treinamento. Cada imagem de treino exclui todos os doadores do seu fold e seu exame; validação usa somente a biblioteca de treino. As 51 imagens de teste permanecem reservadas. As anotações internas da imagem avaliada não participam do registro ou da busca. Os mapas são projetados no recorte nativo e espelhados junto à imagem no treinamento. Os hashes, doadores, seleção, cobertura e tempo de preparação são salvos em disco. Não há consulta a referências internas na inferência. A geometria OOF da cápsula é reutilizada do protocolo existente; esta exclusão direta de anotações não equivale a refazer todos os segmentadores de cápsula em uma validação cruzada aninhada. A recuperação fora da cápsula ainda não faz parte destes experimentos.

A latência do modelo usa os mapas já preparados, sem computar o registro; o tempo de preparação é informado separadamente. O relatório compara apenas sementes comuns, com as mesmas imagens e referências A1_50, A2_49 e soft_49, e intervalos percentis de 95% de 10 mil reamostragens por exame. Os intervalos são exploratórios, condicionais às sementes e à seleção na validação, sem ajuste por comparações múltiplas.

## Saídas locais

results/family_g_03/
- guides_k3_deform/: guides.npz (sete planos nativos por índice), protocol.json, library.csv, donors.csv e registration.csv.
- G3b_F8_k3_deform_a0.5_s42/ e G4_F8_k3_deform_a0.5_s42/: best.pth, best.meta.json, summary.json, protocol.json, history.csv, val_N.csv, reader2_N.csv, soft_N.csv, máscaras em resolução original e previews (ultrassom, atlas, modelo, A1, A2 e atenção do G4). O diretório attention/ contém os mapas nativos do G4. As métricas da melhor época são verificadas ao recarregar os pesos.
- report_F8_k3_deform_a0.5/: summary.csv, contrasts.csv, protocol.json.

Os arquivos contêm identificadores de exame e anotações/derivados clínicos; mantê-los no ambiente autorizado, não publicar. Para carregar os pesos: instanciar GuidedFamily(FamilyF(arm), variant, alpha) com o protocolo correto e carregar best.pth; fornecer sete mapas nativos explicitamente em guide (sem usar anotações da imagem-alvo). O cache usa os mesmos arquivos locais de G1b e o treino requer CUDA e os artefatos de controle da família F. O novo ramo deve ser avaliado antes de concluir que melhora a segmentação ou de avançar para fibrose.
