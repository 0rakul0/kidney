# Família G9 — diagnóstico da cobertura e complementaridade anatômica

A3 permanece a referência derivada de concordância interanotadores A1/A2. Não é um terceiro anotador independente. A literatura distingue córtex de parênquima quando as pirâmides não são distinguíveis (https://pmc.ncbi.nlm.nih.gov/articles/PMC4808817/ e https://pmc.ncbi.nlm.nih.gov/articles/PMC6656660/). Essa recomendação sustenta preservar incerteza, não classificar automaticamente o parênquima como córtex.

## G9a: expansão da região candidata

Margens predefinidas 0, 2, 5, 10 e 15% do menor eixo da caixa delimitadora da cápsula predita. Raio inteiro em pixels arredondado para cima, dilatação por distância euclidiana, limitada ao campo da imagem. Máscaras vazias permanecem vazias. A expansão usa somente a predição original, não a anotação. Auditoria dos 234 casos de treino OOF e 50 de validação, separados por exame, sem teste independente. Cobertura por tecido, pixels recuperados, pixels externos e IoU da região candidata com a máscara manual. Cobertura é teto de recall, não desempenho de segmentação.

## G9b: complementaridade

A decomposição anatômica ideal, assumindo classes exaustivas, é parênquima = rim - CEC, córtex = parênquima - medula. Na prática, ausência de rótulo interno não prova que seja córtex. A auditoria usa A1 e A2 separadamente (quando completos), compara com o próprio leitor e com o outro leitor, e quantifica regiões internas sem rótulo. Comparações com o próprio leitor são testes de consistência, não medidas de precisão independentes. A3 é avaliado apenas em pixels acordados e fundo fora de ambas as cápsulas; não preenche regiões discordantes.

Inferência nas 50 imagens de validação com os três checkpoints G8c1 existentes. Para cada margem: recorte, pré-processamento e consulta ao atlas original são refeitos com o suporte expandido. A margem 0 é verificada contra métricas arquivadas. Atlas exclusivamente de treino, sem doador do mesmo exame. Não há retreinamento nem escolha automática da margem ótima.

- direct: argmax das quatro classes.
- residual_argmax: região candidata menos medula e CEC do argmax. Altera somente pixels classificados como fundo dentro da região; não constitui evidência independente.
- residual_aux: usa escores sigmoid das cabeças auxiliares medular e CEC com limiar fixo 0,5, prioridade CEC > medula em sobreposição. O restante da região candidata é atribuído a córtex apenas para testar o risco dessa hipótese. Esses escores não são probabilidades calibradas e compartilham características do backbone.
- selective_cortex: interseção do córtex direto, córtex complementar auxiliar e escore cortical auxiliar >= 0,5; não é segmentação completa. Pixels não selecionados não são declarados medula nem fundo anatômico.

Reportar Dice/IoU de A1/A2/soft comparáveis aos experimentos prévios, além de precisão, recall e contagens de córtex e parênquima nos pixels com rótulo conhecido ou fundo externo. Reportar separadamente pixels corticais atribuídos a áreas sem referência interna. A avaliação seletiva inclui falsos negativos fora da seleção; não confundir precisão seletiva com acurácia global. Resultados condicionados à validação exploratória.

## Execução (PowerShell)

```powershell
git pull --ff-only origin main
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_g9_geometry.py" -v
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g9_diagnostics --arm G9a
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g9_diagnostics --arm G9b
```

G9a não executa inferência. G9b exige CUDA e os pesos completos G8c1 e G3b locais. --original-only restringe G9b à margem zero, --seed permite diagnóstico de uma seed, --root permite saída alternativa. Diretório deve ser novo; não sobrescreve experimentos anteriores.

Arquivos: results/family_g_18/G9a/G9a_resultados.zip e results/family_g_18/G9b/G9b_resultados.zip. CSVs coverage, annotation_complement, a3_complement, prediction_metrics e prediction_details, protocolo e auditoria dos doadores.

## Próximas decisões

Se a expansão recuperar cobertura mas o modelo não aproveitar os pixels, retreinar com suporte expandido, aprender o contorno renal e preservar supervisão de tecidos fora da máscara inicial. Se o complemento rígido aumentar falsos positivos, usar duas cabeças (renal e anatômica condicional) e supervisão parcial de parênquima, não inventar córtex. Se necessário, retreinar o backbone e especialistas com separação por exame e predições OOF; validar hiperparâmetros sem acessar teste. A intensidade não deve ser o único critério de seleção cortical; mesmo segmentação multimodal baseada na imagem pode produzir viés de seleção. Validar descritores em imagens originais sem CLAHE, comparar máscaras manuais e automáticas, quantificar sensibilidade à seleção de ROI e distinguir análise cortical de parenquimatosa. Não produzir diagnóstico clínico nem espessura física sem escala espacial válida.

G9c-f são hipóteses condicionais, não implementadas nesta rodada. A avaliação diagnóstica não demonstra validade clínica nem melhoria de generalização.
