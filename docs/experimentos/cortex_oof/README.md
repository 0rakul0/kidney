# Revisão das máscaras do córtex e ajuste por resolução

[Comparação principal](tabelas.md) · [Métricas por resolução](comparacao.csv) · [Histórico completo](epocas.csv) · [Métricas por imagem](por_imagem.csv) · [Subgrupos](subgrupos.csv) · [Resumo em JSON](metricas.json)

## Pergunta do experimento

Ao partir da mesma U-Net destilada e manter os mesmos contornos renais previstos, qual resolução de ajuste oferece melhor sobreposição com a anotação manual? O objetivo secundário é verificar em quais imagens o recorte da cápsula restringe a segmentação do córtex.

## Texto para os resultados e a discussão

Na validação de 50 imagens de 40 exames, o ajuste a 256 × 256 apresentou a maior IoU média das três estruturas (0,5007) e o menor tempo mediano de inferência intrarrenal (9,24 ms por imagem). Antes desse ajuste, a IoU média nos mesmos recortes era 0,4934. A diferença pareada de 0,0074 teve intervalo exploratório de 95% de −0,0056 a 0,0205. O resultado não estabelece superioridade sobre a aluna original.

O ajuste a 384 × 384 obteve a maior IoU do córtex (0,4012), seguido pela resolução nativa (0,4003), por 256 × 256 (0,3920) e por 512 × 512 (0,3908). A diferença de IoU cortical entre 384 e 256 foi de 0,0091 com os valores sem arredondamento. Houve melhora em 28 imagens, mas o intervalo de 95% de −0,0085 a 0,0278 incluiu zero. A resolução de 384 também elevou a latência mediana para 17,09 ms. Nenhuma das comparações de IoU média com 256 excluiu zero. O maior custo computacional das resoluções superiores ainda não se justifica pelo desempenho observado.

No ajuste a 256, a IoU cortical média foi de 0,1158 nos sete casos em que a cápsula prevista excluiu pelo menos metade do córtex de referência e de 0,4370 nas demais 43 imagens. A diferença é descritiva. O agrupamento usa a própria referência e a previsão final é restrita à máscara da cápsula. Uma região excluída por essa máscara não pode ser recuperada pelo modelo intrarrenal, independentemente da resolução. O estudo sugere priorizar a revisão dos contornos e a cobertura da cápsula antes de ampliar a rede.

A rodada anterior obteve IoU de 0,6082 com imagens previamente recortadas pela referência manual e um modelo de cápsula diferente. A mudança simultânea de entrada, pesos da cápsula e protocolo de treinamento impede atribuir a diferença entre rodadas apenas ao uso de recortes fora da amostra. Os pesos ativos da aplicação permanecem inalterados.

[Diferenças pareadas do córtex](comparacao_cortex.csv) · [Auditoria por imagem](auditoria_por_imagem.csv) · [Partições dos modelos de cápsula](particoes_capsula.csv) · [Histórico da cápsula](treinos_capsula.csv)

## Revisão técnica do córtex

Reconstruímos os mapas multiclasse a partir dos polígonos preenchidos dos dois anotadores. Dentro da cápsula de cada anotador, a medula tem prioridade sobre o córtex e o complexo ecogênico central (CEC) prevalece sobre ambos. Para o primeiro anotador, os 284 mapas reconstruídos coincidiram pixel a pixel com os rótulos do conjunto anterior dentro do recorte manual. Mantivemos o primeiro anotador como referência do treino e da validação. As divergências sinalizam casos para revisão clínica, sem substituir ou corrigir automaticamente a referência.

| Amostra | Imagens | Com dois contornos | Dice médio entre anotadores | IoU média entre anotadores | Dice abaixo de 0,50 | Casos na fila prioritária |
|---|---:|---:|---:|---:|---:|---:|
| Treino | 234 | 226 | 0,5990 | 0,4562 | 67 | 83 |
| Validação | 50 | 50 | 0,6128 | 0,4696 | 13 | 16 |

A inspeção visual das 24 pranchas mostrou diferenças na extensão dos arcos e na posição das bordas. Nos casos 009 a 012, por exemplo, as regiões anotadas coincidem apenas em parte. Nos casos 001 a 008, falta a segunda anotação de córtex. Excluímos apenas esses oito pares do cálculo de concordância. Todas as 284 imagens permanecem no experimento.

A fila inclui qualquer caso com ausência de um segundo contorno, Dice entre anotadores abaixo de 0,50, razão entre a maior e a menor área de pelo menos 2 ou mais de 5% do córtex bruto do primeiro anotador fora da cápsula manual. Os critérios se sobrepõem. Dos 80 pares com Dice abaixo de 0,50, 34 têm pelo menos o dobro da área em um dos contornos. O caso 113 teve 15,4% do contorno preenchido fora da cápsula manual, o maior percentual registrado. Os critérios são de triagem e não constituem uma decisão sobre qual anotador está correto.

Na pasta local results/cortex_full_oof, abra revisao.html para consultar a fila. O número de caso é a coluna rank em fila_cortex.csv. A planilha em CSV revisao_com_metricas.csv relaciona os 50 casos de validação às quatro previsões. As pranchas de revisão mostram os dois contornos manuais. O azul-claro cobre o amarelo nas regiões de coincidência.

### Casos em que a cápsula excluiu a região anotada

Em média, a máscara renal prevista deixou de fora 15,34% da área cortical manual no treino e 18,97% na validação. Na validação, a mediana foi 6,29%. A média alta reflete casos com perdas extensas. A fração considera os pixels do córtex anotado fora da máscara binária, inclusive quando ainda estão dentro da caixa retangular de recorte.

| Conjunto | Pelo menos metade da área excluída | Área toda excluída | Também na fila de anotação |
|---|---:|---:|---:|
| Treino | 22 | 3 | 12 |
| Validação | 7 | 1 | 2 |

A triagem de anotação e a de cobertura são independentes. A segunda encontrou 15 casos adicionais fora da primeira fila. No conjunto de validação, as previsões de cápsula excluíram 100% do córtex manual no caso 119, 85,0% no 137, 71,4% no 284, 70,3% no 128, 68,4% no 281, 66,5% no 056 e 63,5% no 219. Nos casos 281 e 284, os dois anotadores concordaram integralmente sobre o córtex, apesar da baixa cobertura da cápsula prevista. Esses casos merecem atenção ao revisar o primeiro modelo.

A seção de cobertura em revisao.html mostra o limite manual da cápsula em amarelo e a previsão em azul-claro. O verde identifica o córtex manual dentro da previsão e o vermelho indica a porção excluída. O arquivo cobertura_critica.csv contém os 29 registros.

## Geração dos recortes fora da amostra

1. Separamos 234 imagens de 190 exames para treino e 50 imagens de 40 exames para validação. Os 51 arquivos de teste não entraram em treinamento nem em avaliação nesta rodada. O procedimento verifica os identificadores de exame e os hashes no manifesto original e também compara os pixels completos entre os grupos processados. Não se pode inferir independência por paciente a partir do identificador de exame.
2. Partimos das ultrassonografias completas. O conjunto anterior continha imagens previamente recortadas com a cápsula manual. Os cinco modelos históricos de validação cruzada reutilizavam exames reservados na partição atual e por isso ficaram fora desta rodada.
3. Dividimos os exames de treino em três grupos, com semente 42. Treinamos do zero três U-Nets de cápsula com 16 canais iniciais, cada uma usando apenas os outros dois grupos de treino. Cada rede usou entrada 256 × 256, CLAHE, lote 8, AdamW, taxa 0,001 e 25 épocas fixas com entropia cruzada binária e Dice. O limiar foi 0,5, mantendo o maior componente conectado. A escolha dos pesos de cápsula não utilizou o desempenho nos exames retidos.
4. Cada exame de treino recebeu a previsão do modelo que o excluiu. Na validação, os três modelos eram elegíveis, pois nenhum viu esses exames. Atribuímos cada exame a um deles com a mesma regra de embaralhamento, sem escolher o modelo por desempenho. As quatro resoluções receberam exatamente as mesmas previsões de cápsula.
5. A caixa da região prevista inclui margem de 12% da maior dimensão, com mínimo de 4 pixels, limitada à imagem. A segmentação final fica restrita ao interior da máscara prevista. Os 284 recortes foram não vazios. A IoU média da cápsula foi 0,7487 no treino e 0,7573 na validação. O Dice médio foi 0,8455 e 0,8452, respectivamente.

## Comparação das resoluções

O experimento ajusta a rede intrarrenal. A resolução da rede de cápsula permaneceu fixa. Cada variante partiu da mesma U-Net aluna de 32 canais iniciais, originalmente treinada a 256 × 256. Ajustamos todos os pesos por cinco épocas em cada resolução. Assim, o estudo compara adaptação em curto prazo, não treinamento completo do zero em cada tamanho.

- As três entradas quadradas usam interpolação linear para a imagem e vizinho mais próximo para rótulos e máscara. A condição nativa mantém as dimensões do recorte de cada imagem. Não há ampliação até um tamanho máximo comum. O maior recorte por área no treino mediu 886 × 602 pixels e o maior na validação, 1.016 × 621 pixels, em largura × altura. A condição nativa também preserva a proporção geométrica.
- Os lotes agrupam regiões de dimensões semelhantes. A ordem dos exemplos e o espelhamento horizontal por lote seguem a mesma semente. Margens de zeros à direita e abaixo completam os lotes até múltiplos de 16. A função de perda ignora as margens. Na validação o lote é unitário. A convolução e a normalização ainda podem responder ao preenchimento.
- Usamos três canais, imagem após CLAHE, imagem mascarada e máscara da cápsula. O otimizador AdamW usa taxa de aprendizado 0,00002, decaimento de pesos 0,00001, lote 4, precisão mista e semente 42. Escolhemos a Dice Loss porque foi o melhor ajuste isolado do piloto anterior. Salvamos também Focal Loss com gama 2, Boundary Loss com distância assinada normalizada e a soma das três perdas na validação, apenas para acompanhamento.
- No treino, a região fora da cápsula prevista recebe rótulo de fundo. Na avaliação, a referência permanece inteira. Interpolamos as probabilidades para a resolução original e só então selecionamos a classe. Calculamos primeiro a média das três estruturas em cada imagem e depois a média das 50 imagens. Duas máscaras vazias da mesma classe recebem 1 na rotina de avaliação do projeto.
- Selecionamos a época de maior IoU média entre 1 e 5. A época zero acompanha o desempenho antes de qualquer atualização, mesmo se superar o melhor ajuste. Para a diferença pareada de IoU, reamostramos os 40 exames 10.000 vezes com reposição, mantendo juntas as imagens do mesmo exame e calculando médias por imagem. Os percentis 2,5 e 97,5 oferecem um intervalo exploratório. A seleção de época, uma única semente e a reutilização da validação limitam a força das conclusões.
- O tempo de treino soma cinco épocas, incluindo a montagem dos lotes e a transferência para a GPU. Exclui pré-processamento inicial, validação e gravação. O pico de memória corresponde ao máximo alocado pelo PyTorch até o fim das cinco épocas. A latência mede apenas a U-Net intrarrenal em precisão simples, uma imagem por vez, com três aquecimentos e sincronização da RTX 3050. O P90 é o percentil 90 dos 50 tempos. O custo da cápsula não entra nessa medição.

## Arquivos e reprodução

O diretório local results/cortex_full_oof guarda as previsões, os pesos experimentais, a divisão por exame e as 24 pranchas. A pasta de documentação guarda os resultados agregados e os índices numéricos de caso. Em por_imagem.csv, case acompanha a ordem da fila local. Nos CSVs, dice, focal, boundary e combined são perdas. Os nomes terminados em _dice ou _iou são métricas de segmentação. Os prefixos vs_original256, vs_best256 e vs_own_initial indicam a referência de cada diferença.

Execute na raiz do repositório com uma pasta de saída nova. O código depende dos arquivos locais de entrada e de uma GPU CUDA. As pequenas diferenças numéricas de execução na GPU podem afetar a ordem de resultados próximos.

~~~powershell
.venv/Scripts/python.exe -m src.segmentation.experiments.crossfit_capsule results/oof_reproducao
.venv/Scripts/python.exe -m src.segmentation.experiments.review_cortex_oof results/oof_reproducao
.venv/Scripts/python.exe -m src.segmentation.experiments.train_oof_resolutions results/oof_reproducao
.venv/Scripts/python.exe -m src.segmentation.experiments.review_capsule_coverage results/oof_reproducao
.venv/Scripts/python.exe -m src.segmentation.experiments.report_oof_resolutions results/oof_reproducao results/oof_reproducao/relatorio
~~~


