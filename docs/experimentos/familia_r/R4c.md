# R4c — modelo estatístico de forma, recurso complementar

A visualização 3D é uma extensão opcional do mestrado, não o objetivo
central nem um requisito de conclusão. As prioridades são a curadoria
Web, a segmentação cooperativa AC-MoE e a caracterização do córtex no
plano observado. R4c estima somente a envoltória renal. Não infere
córtex, medula, CEC, intensidade ou fibrose em regiões não observadas.

## Protocolo

Usa os resultados concluídos do R4b (inventory.csv, shape_prior.json,
validation.csv) e o manifesto do download TRUSTED. Os hashes do
inventário e manifesto devem coincidir com os registrados pelo R4b.
Preserva os folds: 1–3 treino, 4 validação, 5 reservado. Não carrega
voxels do fold 5. Exclui máscaras de treino que tocam a borda.
As geometrias nativas são recalculadas em blocos e comparadas com o
inventário. As máscaras canônicas de 129³ a 1,5 mm são guardadas em
cache local, com hash da fonte, do código, da geometria de referência
e do conteúdo. Não se altera a resolução dos dados originais.
Na primeira execução será necessário reler as máscaras elegíveis;
as seguintes reutilizam o cache verificado. Se o código ou fonte
mudar, renomear o cache obsoleto antes de reconstruí-lo.

## Modelo

SSM de campos de distância com sinal (SDF): subamostragem da grade
canônica para 65³, 3 mm, distâncias truncadas a +/-18 mm. A
orientação no plano é padronizada pelo sinal do terceiro momento
das coordenadas do contorno preenchido. A direção de profundidade
não é identificável por um único corte, portanto os campos de
treino são promediados com sua reflexão na profundidade. Isso
impõe simetria fora do corte; não modela toda a assimetria renal.
A PCA pondera igualmente cada paciente, independentemente de
quantos rins possui. Até seis modos são mantidos.

O ajuste usa somente a máscara observada, em coordenadas canônicas
já conhecidas. Resolve mínimos quadrados regularizados (0,25)
entre o SDF 2D e a seção central do modelo, com maior peso perto
da borda (distância <=9 mm) e coeficientes limitados a +/-2,5.
Interpola o campo na grade fina e aplica uma correção local
gaussiana (sigma=6 mm) para respeitar o contorno fornecido.
O corte observado é preservado exatamente. Os parâmetros são
fixados antes da execução real, sem ajuste na validação.

## Comparação

- R4b_prior: taper paramétrico com a mediana de treino do R4b.
- SSM_mean: forma média, sem modos ajustáveis, com correção do corte.
- SSM_PCA: forma média mais os modos ajustados ao corte.

Validação no mesmo plano central PCA do R4b e em dois planos
paralelos deslocados +/-9 mm. O centro, orientação PCA e a posição
do plano no volume de referência são informações oracle usadas
na avaliação controlada. O estimador pressupõe que o plano seja
central, mesmo nos cenários deslocados. As métricas são calculadas
no volume completo e penalizam voxels previstos fora da grade.
Cortes deslocados com menos de 16 pixels renais são registrados
como não avaliáveis para todos os métodos. O Dice/IoU do plano
central do R4b deve reproduzir o arquivo anterior por rim.
Não é uma avaliação de cortes oblíquos nem de pose desconhecida
no KidneyUS; não é validação clínica. Não se exige superar o R4b
para concluir a pesquisa principal.

## Executar

    .venv\Scripts\python.exe -m pytest tests/test_r4c_shape.py -v
    .venv\Scripts\python.exe -m src.reconstruction.r4c_shape

CPU; depende de numpy, scipy e nibabel. Não utiliza GPU nem
pesos do AC-MoE. Saídas separadas em results/family_r_04/:
shape_model.npz, canonical_cache/, validation.csv, summary.json,
protocol.json. Enviar somente os três arquivos de relatório,
não os volumes nem os parâmetros derivados do dataset.
O visualizador R4a existente permanece disponível; esta etapa
não cria outro visualizador nem executa segmentação intrarrenal.

Quatro testes sintéticos locais passaram, verificando preservação
do corte, simetria em profundidade, ponderação por paciente,
penalização de voxels fora da grade e exclusão do fold reservado.
O runner foi compilado. A execução com NIfTI reais não foi
validada neste ambiente, que não contém o TRUSTED nem nibabel.

## Resultados reais reportados em 22/12/2026

35 rins de 24 pacientes de treino; 12 rins de 7 pacientes de validação;
8 pacientes de teste reservados. 108 avaliações (3 posições, 3 métodos,
12 rins), sem cortes deslocados descartados. Os hashes do CSV e do
modelo coincidem com o protocolo enviado pelo pesquisador. Não publicar
o modelo derivado do dataset ou arquivos por paciente.

| Corte | Dice R4b | Dice SSM_mean | Dice SSM_PCA |
|---|---:|---:|---:|
| -9 mm | 68,636% | 71,062% | 68,791% |
| central | 91,441% | 89,726% | 92,474% |
| +9 mm | 67,870% | 70,581% | 68,388% |

No plano central, IoU 84,269%, 81,634%, 86,037%; erro absoluto mediano
de volume 6,712%, 12,063%, 5,605%, respectivamente. Dice balanceado por
paciente 91,467%, 89,287%, 92,570%. SSM-PCA supera R4b em +1,033 ponto
percentual no Dice médio central, mas perde robustez fora desse plano.
Não extrapolar para uma imagem de orientação desconhecida.

Decisão: encerrar a expansão de arquitetura 2D->3D por ora. Preservar
R1–R4c como ensaios complementares. R4d (rede 2D->3D) suspenso. R5a usa
a envoltória paramétrica como demonstração opcional, não seleção de
SSM-PCA para aplicação clínica. A pesquisa principal volta para G/H.
Ver [H1a](../familia_h/H1a.md).
