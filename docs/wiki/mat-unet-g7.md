# MAT-UNet no protocolo intrarrenal da G7

Esta implementação reconstrói a segunda tarefa de [Diagnostics 15, 1978 (2025)](https://doi.org/10.3390/diagnostics15151978), seções 2.1 a 2.5 e figuras 1 a 5. A comparação local mede o desempenho dos sistemas completos. A G7 usa cápsula prevista e guias. A MAT-UNet recebe apenas a imagem original. Assim, uma diferença de desempenho não pode ser atribuída exclusivamente ao mecanismo de atenção.

## Partição e referências

O programa valida o manifesto agrupado de 335 imagens e os folds do controle G7. Confere identidade, exame e hashes das imagens e máscaras de desenvolvimento, sem carregar pixels ou máscaras do teste. São 234 imagens de treino, 50 de validação e 51 reservadas. A validação inclui 40 exames.

O braço principal `g7` usa a média de A1 e A2 nos 225 casos de treino com os dois leitores completos e somente A1 nos outros 9. O critério para seleção é a média das IoUs de córtex, medula e CEC por imagem em A1, como na G7 controle. A2 é reportado separadamente nas 49 imagens completas. A comparação usa as sementes 42, 123 e 2026, sem ensemble nem escolha da melhor semente.

O braço opcional `a2` mantém os exames nas divisões da G7, exclui do treino as 9 imagens com A2 incompleto e seleciona pelo Dice médio na validação A2. Esse braço aproxima a escolha do artigo, que usou apenas o segundo especialista e uma divisão própria de 226/32/65. Os resultados não reproduzem a coorte publicada.

## Implementação e escolhas locais

- Encoder de 16 a 256 canais, quatro conexões laterais, MCPAM nos estágios e após TBMSM. Três ramos de atenção espacial com projeções 3/5/7 e escala 1/√(3C). A saída tem quatro logits, incluindo fundo.
- Como o artigo não fixa todos os detalhes, adotamos quatro grupos na convolução agrupada, quatro cabeças por ramo e a entrada de cada bloco como fonte da atenção MCPAM. A implementação tem 36.663.620 parâmetros. Não foram usados pesos externos.
- SGD com lote 4, 30.000 atualizações por semente, momento 0,9, decaimento de pesos 0,0001 e taxa inicial 0,01 com decaimento polinomial de expoente 0,9. Média de entropia cruzada e perda Dice das três estruturas. Aritmética mista BF16 em CUDA e perda em FP32.
- Recortes aleatórios de 512 × 512 na grade original, intensidade em [0,1], rotação de até 15 graus, espelhamento horizontal, ruído gaussiano e variação de brilho e contraste. Transformações geométricas compartilhadas com as máscaras. Nenhuma máscara delimita a entrada.
- Validação no passo 50 e a cada 250 passos. A imagem inteira é coberta por janelas de 512, com preenchimento quando necessário e soma de probabilidades nas sobreposições antes do argmax. A média teria o mesmo argmax.
- O relatório usa Dice e IoU por imagem. Calcula MAT-UNet menos G7 controle nas mesmas imagens e sementes, faz média das diferenças entre sementes por imagem e reamostra exames em 10.000 réplicas para o intervalo percentil de 95%. O intervalo é exploratório, condicionado aos checkpoints escolhidos na validação. Não mede a variância de retreinar a rede.

## Execução na raiz do projeto

```powershell
.venv\Scripts\python.exe -m src.segmentation.experiments.mat_unet_train
```

A mesma chamada retoma o último estado compatível após uma interrupção. Não iniciar processos simultâneos no mesmo diretório. O programa registra protocolo, histórico, pesos, estado do otimizador e métricas em `results/mat_unet_g7/g7/s<semente>`. Use `--mode a2` para o braço secundário ou `--smoke` para verificar duas atualizações em diretório separado.

Para inspecionar o melhor checkpoint disponível enquanto o treino está em andamento, execute

```powershell
.venv\Scripts\python.exe -m src.segmentation.experiments.mat_unet_compare --preview
```

O arquivo `preview.csv` é uma fotografia do momento da chamada. Ao concluir cada semente, o treinador gera automaticamente `comparison_N_seeds.csv` com as sementes concluídas. A comparação planejada usa `comparison_3_seeds.csv`. Esses arquivos são de validação. O teste final continua reservado.
