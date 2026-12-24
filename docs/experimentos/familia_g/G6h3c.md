# G6h.3c — Auditoria espacial e dos descritores após a propagação capsular

## Objetivo e estado da etapa

Localizar, por imagem e por exame, os ganhos, as perdas e as indisponibilidades
observados na [G6h.3b](G6h3b.md). A auditoria utiliza as predições já salvas em
`results/family_g_14`. A execução padrão usa CUDA e grava uma saída separada,
em `results/family_g_15_cuda`. A implementação anterior em CPU continua
disponível por `--device cpu`, com saída em `results/family_g_15`.

A pergunta é: **a expansão recuperou córtex na faixa nova, modificou acertos na
região original ou alterou a composição dos descritores?** O registro dos
[resultados de 24/12/2026](G6h3b_resultados_20261224.md) explica a escolha desta
etapa: os ganhos contra A2 coexistem com perda de precisão contra A1, alterações
internas da segmentação e piora de algumas medidas espaciais.

A implementação inclui verificações sintéticas de paridade entre
as operações Torch e a referência NumPy. **A execução CUDA integrada com o
dataset real ainda precisa ser validada na máquina que contém a GPU e as
saídas completas.** Não há resultado real novo da G6h.3c documentado aqui.

## Desenho preservado

| Componente | Política da auditoria |
| --- | --- |
| Modelos internos | `G3b`, `G6g_none`, `G6g_mean`, `G6g_individual`. |
| Controle | `native04` do mesmo modelo interno e da mesma seed. |
| Candidatas | `prob_035`, `prob_030` e `band_only`. |
| Seeds | 42, 123 e 2026, tratadas como réplicas computacionais. |
| Referências | A1: 50 imagens/40 exames; A2: 49 imagens/39 exames. |
| Predições de origem | 16 combinações de modelo/cápsula × 3 seeds × 50 imagens: 2.400 máscaras salvas. |
| Geometria espacial | Setores derivados de `native04`, comuns aos braços e leitores. |
| Descritores | Os 41 valores por perfil já produzidos na G6h.3b são reutilizados. |
| Computação padrão | PyTorch/CUDA nas operações de máscaras, contagens e transições; CPU na leitura, geometria e relatórios. |
| Alternativa explícita | `--device cpu` preserva a implementação NumPy e os resultados anteriores. |
| Decisão de modelo | Nenhuma promoção, retreinamento ou substituição de checkpoint. |
| Natureza da análise | Exploratória; mantém o registro de exposição prévia da coorte. |

O produtor recalcula as contagens espaciais a partir das máscaras salvas e das
anotações. **Ele não reexecuta a rede e não recalcula os 41 descritores a partir
da imagem.** Para estes últimos, valida a integridade da fonte, a coorte, o
esquema e a disponibilidade dos valores; depois recalcula erros e agregações.

## Execução em CUDA e equivalência dos resultados

O caminho CUDA transfere para a GPU os arrays necessários a uma comparação,
calcula as operações booleanas das máscaras, as contagens por região e o mapa
de transições, e devolve as contagens e o mapa final à CPU. As reduções usam
inteiros de 64 bits; as razões e os deltas usam a mesma aritmética da referência
NumPy depois da transferência. Não há precisão mista ou arredondamento de
contagens para ponto flutuante.

Os setores continuam sendo definidos pela geometria de `native04` na CPU,
com o mesmo algoritmo da etapa anterior. A leitura e verificação dos PNGs,
os hashes, a reutilização dos 41 descritores, a agregação por exame e a escrita
dos CSVs/HTML também permanecem na CPU. Assim, o uso da GPU não muda o desenho
científico nem exige treinar ou carregar novamente um modelo.

A memória da GPU é usada por comparação, sem acumular todas as predições do
estudo no dispositivo. Na GPU de 8 GB do projeto, o consumo efetivo ainda
precisa ser observado e depende da resolução das imagens e da memória livre.
O tempo total também depende da leitura dos arquivos e da produção dos PNGs;
a implementação não pressupõe um ganho fixo de velocidade.

Na preparação de uma execução nova, o código verifica a disponibilidade do
CUDA e executa uma verificação sintética de paridade com a referência CPU, incluindo
contagens, métricas, mapas e geometria indisponível. O protocolo registra o
dispositivo, as versões e o resultado dessa verificação. Falta de CUDA ou erro
na GPU é reportado; o modo solicitado não muda silenciosamente para CPU.

Os cinco módulos da implementação CPU permanecem preservados. O caminho CUDA
usa módulos próprios e registra seus hashes além dos hashes da referência.
As pastas `family_g_15` e `family_g_15_cuda` têm selos independentes, permitindo
preservar e coletar um resultado CPU anterior mesmo depois desta atualização.

## Fontes e verificações

Uma execução nova precisa das saídas locais completas da G6h.3b e das fontes
registradas nos seus protocolos, incluindo a G6h.3a
(`results/family_g_13`) e a H4a.1 (`results/family_h_08`). Também utiliza as
imagens e anotações originais de validação para verificar alinhamento e gerar
o visualizador. O ZIP reduzido de uma coleta anterior não substitui essas
pastas.

As verificações exigidas incluem:

- Integridade das saídas seladas e da cadeia G6h.3b → G6h.3a/H4a.1.
- Correspondência dos arquivos de código com os hashes registrados.
- 2.400 máscaras previstas e correspondentes aos registros de origem.
- 50 imagens originais e 99 referências manuais correspondentes às fontes.
- Esquema e coorte completos dos 2.499 perfis: 2.400 automáticos e 99 manuais.
- Correspondência dos MAEs agregados reutilizados com a tabela da G6h.3b,
  com tolerância absoluta de `1e-8`, preservando suas coortes válidas.
- Recomputação de `dice`, `recall`, `precision_known`, `reference_px`,
  `predicted_px` e `hit_px` em 19.008 linhas de sobreposição por
  leitor/modelo/cápsula/seed/setor, com tolerância absoluta de `1e-12`.
- Ausência de predições fora de seu suporte, rótulos fora de `0..3`, cápsulas
  não aninhadas, referências fora da máscara manual ou arquivos incompletos.

`source_replay.csv` registra essas verificações das fontes. A contagem de
perfis nessa tabela indica **validação de esquema e reutilização dos valores**;
não deve ser apresentada como uma nova reprodução dos descritores a partir
dos pixels. A reprodução de inferência da G6h.3b continua sendo um resultado
da etapa anterior.

## Execução no Windows e no PyCharm

Na instalação registrada na última coleta:

```powershell
cd G:\kidney
git pull --ff-only origin main
.\.venv\Scripts\python.exe auditar_propagacao_capsular.py
```

O arquivo pode ser executado **sem argumentos no PyCharm**, usando o
interpretador da `.venv`. Esse comando seleciona **CUDA por padrão**. O script
determina a raiz pelo seu próprio caminho;
não depende do diretório de trabalho escolhido na IDE. Se o projeto estiver
em `D:\kidney` ou em outra pasta, use essa instalação. `G:` é o caminho
recebido na rodada de 24/12/2026, não uma unidade fixada no código.

Para verificar os pré-requisitos CUDA sem produzir a auditoria:

```powershell
.\.venv\Scripts\python.exe auditar_propagacao_capsular.py --check-only
```

Para conferir e reunir novamente os agregados de uma auditoria já completa:

```powershell
.\.venv\Scripts\python.exe auditar_propagacao_capsular.py --collect-only
```

Uma auditoria CUDA nova usa NumPy, SciPy, OpenCV, Pillow e uma instalação do
PyTorch com CUDA funcional na `.venv`. O preflight distingue ausência do
PyTorch, indisponibilidade de CUDA e erro de inicialização/operação da GPU.
Ter a placa instalada não substitui essa conferência do ambiente Python.

Para executar explicitamente a implementação anterior em CPU:

```powershell
.\.venv\Scripts\python.exe auditar_propagacao_capsular.py --device cpu
```

Para coletar uma saída CPU anterior, sem produzir a auditoria CUDA:

```powershell
.\.venv\Scripts\python.exe auditar_propagacao_capsular.py --device cpu --collect-only
```

A coleta de uma auditoria já pronta usa a biblioteca padrão do Python;
dispensa o dataset, PyTorch e CUDA, mas precisa das saídas locais completas,
de seus selos e do código correspondente. O modo padrão coleta a pasta CUDA;
`--device cpu` seleciona a pasta CPU. Ambos preservam a ausência de uma nova
execução de modelos.

Se a pasta selecionada já estiver completa, a chamada confere essa saída e
retorna `verified`; não refaz a análise dos pixels nem a verificação sintética CUDA. Uma pasta
`family_g_15_cuda.building` — ou `family_g_15.building` no modo CPU — indica
trabalho parcial e é preservada. Antes de repetir, confira se existe outro
processo ativo; depois de encerrá-lo, preserve ou renomeie a pasta parcial
para inspeção. Não remova resultados anteriores para forçar aceitação.

## Saídas e pacote de coleta

### Resultado científico local

| Arquivo em `results/family_g_15_cuda` | Conteúdo |
| --- | --- |
| `viewer.html` e `assets/` | Visualizador local e imagens/máscaras de apoio em PNG. |
| `spatial_metrics.csv` | Contagens e métricas por imagem, modelo, candidata, seed, leitor e setor. |
| `exam_summary.csv` | Agregações espaciais por exame, com suporte de cada métrica. |
| `paired_exam_summary.csv` | Agregações espaciais restritas às imagens que possuem ambos os leitores. |
| `descriptor_cases.csv` | Valores e erros dos 41 descritores por comparação local, com elegibilidade e motivo de ausência. |
| `descriptor_exam_summary.csv` | MAEs dos descritores por exame, usando o conjunto comum de cada campo. |
| `exclusions.csv` | Uma linha por fonte/descritor indisponível, além dos casos sem A2. |
| `geometry.csv` | Disponibilidade da geometria setorial de cada imagem. |
| `audit_summary.csv` | Resumo agregado das medidas espaciais. |
| `descriptor_summary.csv` | MAEs pareados dos 41 descritores, com a coorte comum de cada campo. |
| `feature_availability.csv` | Disponibilidade de cada descritor por modelo e seed na própria coorte. |
| `exclusion_summary.csv` | Contagens por descritor e motivo, sem identificadores individuais. |
| `source_replay.csv` | Contagens das verificações de origem e da sobreposição recalculada. |
| `feature_dictionary.csv` | Campos, unidades, unidades dos erros e definições herdadas. |
| `protocol.json` e `complete.json` | Protocolo e selo da saída completa. |

O modo CPU mantém os mesmos nomes de tabelas em `results/family_g_15`.

O painel inclui agregações dos descritores por exame, calculadas no mesmo
conjunto comum das tabelas científicas. A seleção visual contém **oito
descritores de foco**; os CSVs conservam o conjunto completo de **41
descritores**. A seleção serve para inspeção, sem substituir as tabelas
completas nem definir um escore combinado.

| Campo exibido | Foco da inspeção |
| --- | --- |
| `cortex__mean_gray` | Intensidade média cortical. |
| `cortex__p90_gray` | Percentil 90 cortical. |
| `cortex_cec__global__ratio_pct` | Razão global córtex/CEC. |
| `cortex_medulla__global__ratio_pct` | Razão global córtex/medula. |
| `cortex_medulla__near_05__ratio_pct` | Razão córtex/medula no pareamento near_05. |
| `sector_2__area_px` | Área cortical do setor 2. |
| `sector_2__mean_gray` | Intensidade média cortical do setor 2. |
| `sector_2__glcm_contrast` | Contraste GLCM cortical do setor 2. |

### Diagnóstico de cada chamada

Cada chamada CUDA cria `results/capsule_spatial_cuda_validation/<rodada>/`
com:

- `execution.log`.
- `preflight.json`.
- `run_report.json`.
- `capsule_spatial_cuda_bundle.zip`, quando uma saída completa foi verificada e a
  coleta terminou.

Com `--device cpu`, o diagnóstico anterior continua em
`results/capsule_spatial_validation/<rodada>/`, com
`capsule_spatial_bundle.zip`. O nome e o caminho do pacote identificam qual
implementação produziu ou verificou a saída.

O ZIP exporta somente seis tabelas agregadas — `audit_summary.csv`,
`descriptor_summary.csv`, `feature_availability.csv`, `exclusion_summary.csv`,
`source_replay.csv` e `feature_dictionary.csv` — mais o protocolo da etapa,
os protocolos das fontes, os diagnósticos e um manifesto próprio do pacote.

**A coleta exclui imagens, máscaras, visualizador, recursos visuais,
checkpoints, caches e tabelas por imagem ou por exame.** Os protocolos e os
diagnósticos preservam a rastreabilidade e podem conter caminhos ou nomes de
arquivos; o pacote reduzido não deve ser apresentado como uma anonimização
integral dos metadados.

| Estado no relatório | Significado |
| --- | --- |
| `completed` | Uma auditoria nova foi produzida e verificada no dispositivo selecionado. |
| `verified` | Uma saída completa existente foi verificada; não houve nova análise dos pixels. |
| `ready` | O modo `--check-only` confirmou pré-requisitos; não produziu a auditoria. |
| `blocked_inputs` | Faltam dependências, CUDA funcional ou fontes; consultar o preflight. |
| `missing_output` | A coleta foi solicitada antes de existir uma auditoria completa. |
| `incomplete_output` | A pasta `.building` foi preservada; a etapa não está completa. |
| `failed` | A validação ou produção encontrou uma inconsistência. |

O estado da coleta é registrado separadamente. Uma análise concluída não
garante, por si só, que o ZIP tenha sido criado; verifique também
`collection.status`.

## Como usar o visualizador

Abra `results/family_g_15_cuda/viewer.html` no navegador, mantendo a pasta `assets`
ao lado. Não é necessário um servidor web. Os painéis apresentam a imagem
original, a referência manual, a segmentação `native04`, a candidata, a faixa
nova e as transições corticais. É possível filtrar por exame, modelo,
candidata, seed e leitor, ajustar a transparência e inspecionar os setores.
No modo CPU, abra `results/family_g_15/viewer.html`.

As imagens e máscaras conservam suas dimensões nativas. O navegador apenas
desenha os recursos exportados; não redefine as medidas científicas. O setor
2 é um setor geométrico do método, cuja interpretação anatômica depende da
orientação da imagem. `near_05` permanece um descritor herdado do pareamento
espacial da etapa anterior; não é uma nova anotação de tecido.

A ordenação de ganhos e perdas usa as linhas por exame. As comparações
visuais por seed continuam acessíveis, mas não são somadas como se fossem
novos exames. Valores indisponíveis e casos fora da coorte comum são
identificados explicitamente.

### Códigos do mapa de transições

| Código | Significado |
| --- | --- |
| 0 | Sem transição cortical exibida; não significa necessariamente acerto ou verdadeiro negativo. |
| 1 | Ganho cortical correto dentro da cápsula base. |
| 2 | Acerto cortical perdido dentro da cápsula base. |
| 3 | Erro cortical conhecido acrescentado dentro da base. |
| 4 | Erro cortical conhecido removido dentro da base. |
| 5 | Córtex correto recuperado na faixa nova. |
| 6 | Erro cortical conhecido na faixa nova. |
| 7 | Mudança cortical em área de referência desconhecida dentro da base. |
| 8 | Córtex predito em área desconhecida da faixa nova. |
| 9 | Córtex manual não recuperado na faixa nova. |

Os códigos são disjuntos. O código 7 combina mudanças nos dois sentidos para
a exibição; as tabelas mantêm separadamente córtex ganho e perdido em área
desconhecida. Córtex manual fora da cápsula candidata não recebe código 9,
mas continua contando no denominador do recall global.

## Estatística e interpretação

### Transições e sobreposição

`manual & (ref == 0)` identifica área desconhecida. Os negativos conhecidos
são os rótulos manuais 2/3 e o exterior da cápsula manual. Uma mudança de
classe só é denominada ganho ou perda de **acerto** depois da comparação com
a referência.

Para cada ROI, sendo `TP` o córtex corretamente previsto, `P` o córtex
predito, `R` o córtex de referência e `FP_conhecido` o erro conhecido:

```text
Dice = 2 TP / (P + R)
recall = TP / R
precision_known = TP / (TP + FP_conhecido)
```

O Dice conserva toda a predição cortical, inclusive nas áreas desconhecidas;
a precisão conhecida exclui essas áreas de seu denominador. Denominadores
vazios permanecem indisponíveis. O setor 0 representa a imagem inteira; os
setores 1–3 usam a geometria fixa de `native04` quando disponível.

O delta de recall tem decomposição explícita:

```text
new_recall_contribution = córtex correto novo / R
inside_recall_contribution = (acertos ganhos na base - acertos perdidos na base) / R
recall_delta = new_recall_contribution + inside_recall_contribution
```

As contribuições usam o mesmo `R` da ROI. Não se deve dividir médias
agregadas de áreas para produzir uma suposta média da precisão ou da taxa de
recuperação. As unidades e os denominadores estão registrados nas tabelas.

Na agregação espacial, combina-se primeiro as seeds dentro de cada imagem e
depois as imagens do exame. Uma métrica ausente em qualquer seed torna aquela
imagem indisponível para essa métrica; o número de imagens válidas acompanha
o resultado. Seeds e imagens do mesmo exame não aumentam o número de exames
independentes.

O resumo espacial preserva duas coortes: `available_reader` usa as imagens
disponíveis de cada leitor; `paired_A1_A2` restringe ambos às imagens com A1
e A2. Essa segunda restrição é de disponibilidade de referência. As métricas
continuam tendo contagens válidas próprias, que precisam ser conferidas ao
comparar resultados.

### Erro dos descritores e coorte comum

`descriptor_cases.csv` preserva o valor do controle, o da candidata, o da
referência e os dois erros absolutos. O delta local é
`erro_absoluto_candidata - erro_absoluto_base`; valores negativos favorecem a
candidata. Se uma das fontes estiver ausente, o outro erro ainda pode ser
exibido, mas o delta fica indisponível.

`paired_eligible` indica que a imagem possui A2. `common_eligible` exige,
para aquele descritor, valor disponível em A1, A2 e em todas as 16
combinações automáticas e três seeds, incluindo `band_only`. Uma comparação
local pode ser válida e ainda ficar fora da estatística comum por uma
ausência em outra fonte.

Os resumos dos descritores calculam o erro absoluto **antes** de combinar
leitores e seeds, depois combinam imagens do exame e atribuem peso igual aos
exames válidos. `n_images/n_exams` identificam a coorte pareada total;
`n_valid_images/n_valid_exams`, o conjunto comum efetivamente usado. Exames
sem imagens comuns para um campo não recebem MAE zero.

`unit` é a unidade do descritor; `error_unit` é a unidade do erro. Para
descritores em percentuais, os erros e suas diferenças são expressos em
pontos percentuais, sem multiplicar novamente os valores por 100. Nenhum
escore mistura níveis de cinza, pixels, frações ou outras unidades.

A G6h.3c não cria novos intervalos de confiança nem escolhe o melhor modelo.
Os contrastes exploratórios com bootstrap da G6h.3b continuam como referência
estatística. A auditoria prepara a escolha de uma ablação posterior sobre
recorte, guias ou contexto; por si só, não identifica causalmente qual desses
componentes provocou uma mudança e não constitui diagnóstico de fibrose.

## Código e verificação sintética

- [Referência espacial NumPy](../../../src/segmentation/experiments/capsule_spatial.py).
- [Backend Torch/CUDA](../../../src/segmentation/experiments/capsule_spatial_torch.py).
- [Diagnóstico dos perfis](../../../src/segmentation/experiments/capsule_spatial_profile.py).
- [Produtor CUDA](../../../src/segmentation/experiments/capsule_spatial_cuda_audit.py).
- [Produtor CPU preservado](../../../src/segmentation/experiments/capsule_spatial_audit.py).
- [Visualizador](../../../src/segmentation/experiments/capsule_spatial_viewer.py).
- [Runner e coleta CUDA](../../../src/segmentation/experiments/capsule_spatial_cuda_validation.py).
- [Runner e coleta CPU preservados](../../../src/segmentation/experiments/capsule_spatial_validation.py).

Os testes cobrem transições corretas versus erros conhecidos e desconhecidos,
ganho/perda simultâneos, regiões vazias, entradas inválidas, coorte completa,
ausências, unidades, pesos por exame e validação do visualizador/runner. O
caminho Torch acrescenta comparações com a referência NumPy e verificação de
paridade, enquanto os testes de orquestração isolam a seleção do dispositivo,
as saídas e a coleta. Os testes que exigem hardware CUDA são identificados
como ignorados quando esse hardware não está disponível. Não se deve relatar
esses casos como testes CUDA aprovados; a validação na GPU e nos arquivos
reais continua necessária.
