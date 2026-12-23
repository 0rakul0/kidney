# Validação integrada da rodada cortical

Atualização: 23/12/2026. O comando coordena H3b, H4a.1 e G6h.3a e
prepara um pacote de agregados para análise. Não retreina nem promove modelos.

## Comando principal no Windows

Na pasta `D:\kidney`:

```powershell
git pull --ff-only origin main
.venv\Scripts\python.exe validar_perfil_cortical.py
```

O arquivo também pode ser executado sem argumentos no PyCharm usando a
`.venv` do projeto. Ele fixa a raiz pelo local do script/módulo, não pelo
diretório de trabalho escolhido pelo IDE.

Ordem padrão:

1. Conferir dependências, arquivos declarados e o arquivo de desenvolvimento.
2. Executar ou verificar H3b em `results/family_h_06`.
3. Executar H4a.1 em `results/family_h_08`, incluindo replay escalar de H3b.
4. Executar ou verificar G6h.3a em `results/family_g_13`.
5. Verificar os resultados completos e criar um ZIP de agregados.

H4a.1 corrige os metadados de erosão do perfil anterior; `family_h_07`
é preservado. As medidas relativas continuam usando erosão de um pixel.
Veja [H4a.1](familia_h/H4a1.md) para o desenho científico e suas limitações.

## Modos opcionais

| Comando adicional | Finalidade |
|---|---|
| `--check-only` | Conferir ambiente, fontes de validação e selos, sem produzir análises científicas novas. |
| `--stage cpu` | Executar/verificar H3b e H4a.1; não pedir replay da cápsula. |
| `--stage quality` | Somente H3b. |
| `--stage profile` | Somente H4a.1, exigindo H3b já completo. |
| `--stage capsule` | Somente G6h.3a. |
| `--collect-only` | Verificar saídas completas e código produtor e reunir agregados; dispensa dataset, PyTorch e CUDA. |

Exemplos:

```powershell
.venv\Scripts\python.exe validar_perfil_cortical.py --check-only
.venv\Scripts\python.exe validar_perfil_cortical.py --stage cpu
.venv\Scripts\python.exe validar_perfil_cortical.py --stage capsule
.venv\Scripts\python.exe validar_perfil_cortical.py --collect-only
```

`--check-only` lê os pixels de validação por `Archive.cases()` e confere
suas referências/predições arquivadas; não executa a rede da cápsula.
`Archive` também consulta metadados e listas de nomes para conferir as
partições. Nenhum destes comandos inicia inferência ou decodificação dos
pixels de teste. A exposição qualitativa anterior declarada pelo projeto
continua registrada; esta rodada não apaga essa limitação.

`--collect-only` é uma validação da integridade das saídas e do código
produtor. Não representa um novo replay do dataset nem da rede CUDA.
Pode reunir um H4a.1 completo mesmo se suas fontes não estiverem mais
disponíveis localmente; o protocolo de origem permanece no pacote.

## Dependências e estados parciais

As análises precisam do ambiente do projeto com NumPy, SciPy, OpenCV,
PyTorch, torchvision e tqdm, além das dependências transitivas já usadas
pela cadeia. Os erros de importação ficam no diagnóstico. Não são instalados
pacotes nem modificados ambientes automaticamente.

As fontes comuns incluem `native_capsule_04`, H1a/H1b, os arquivos G3b e
as execuções G6g/contexto. H3b depende de H3a; H4a.1 depende de H2b,
H3a e H3b. A cápsula também requer `native_capsule_01`, os checkpoints
por fold e as máscaras brutas de validação.

Sem CUDA, H3b e H4a.1 podem concluir. Se G6h.3a ainda não existir,
fica `pending_cuda`, com situação global `partial`; isso não é conclusão
da rodada completa. Se G6h.3a já estiver completo, o comando confere
seus arquivos, código e fontes, sem exigir novo replay CUDA.

Falha de H3b bloqueia H4a.1 por dependência, mas não impede uma cápsula
independente quando suas fontes e CUDA estão disponíveis. Falha nas
fontes comuns bloqueia as análises dependentes.

Principais estados:

| Estado | Significado |
|---|---|
| `completed` | Etapa executada e saída completa verificada. |
| `verified` | Resultado já existente conferido; não implica novo replay CUDA. |
| `ready` | Pré-requisitos conferidos no modo de checagem; análise ainda não executada. |
| `pending_cuda` | Resultado da cápsula ausente e CUDA indisponível. |
| `blocked_inputs` | Dependências, arquivos ou procedência pendentes. |
| `blocked_dependency` | Etapa anterior necessária não concluiu. |
| `incomplete_output` | Pasta `.building` existente foi preservada. |
| `failed` | Exceção registrada, sem promoção de resultado incompleto. |

O código de saída é zero somente para sucesso no modo solicitado; dois
indica bloqueio, falha ou resultado parcial. Uma falha na coleta do ZIP
é registrada separadamente e não apaga etapas já concluídas.

## Execução interrompida

Uma pasta `.building` pode ser uma execução ativa ou um resultado parcial.
O comando não a remove, não a renomeia e não tenta publicá-la como final.
Confira primeiro se o processo anterior ainda está ativo. Depois de
encerrado, preserve a pasta parcial com outro nome antes de repetir a etapa.
Os arquivos `.building` nunca entram no pacote de resultados completos.

Uma pasta final com selo ausente, adulteração ou arquivos adicionais
também não é aceita. Não editar protocolos ou `complete.json` para
contornar o problema: usar o diagnóstico e preservar a evidência.

## Diagnóstico e arquivo a enviar

Cada chamada cria um diretório único em:

```text
results/cortical_validation/<dataUTC>_<identificador>/
```

- `preflight.json`: ambiente, pré-requisitos e verificações das fontes.
- `run_report.json`: situação geral e por etapa, erros e resultado da coleta.
- `execution.log`: saída do console.
- `cortical_validation_bundle.zip`: agregado das etapas completas disponíveis.

Enviar o ZIP indicado no final da execução. Se a rodada for bloqueada
antes de existir um resultado completo, enviar `preflight.json` e
`run_report.json`; o log pode complementar a análise de uma exceção.

O pacote usa uma lista explícita de arquivos:

| Etapa | Conteúdo científico exportado |
|---|---|
| G6h.3a | `summary.csv`, `contrasts.csv`, `addition_summary.csv` |
| H3b | `overlap_summary.csv`, `overlap_contrasts.csv` |
| H4a.1 | `matched_summary.csv`, `contrasts.csv`, `coverage.csv`, `feature_coverage.csv`, `feature_dictionary.csv` |

Inclui os protocolos, os diagnósticos e um `bundle_manifest.json` próprio.
Não inclui imagens, máscaras, pesos, caches ou tabelas por imagem
(`profile.csv`, `errors.csv`, `sources.csv`, `quality.csv`, `replay.csv`,
`regional_overlap.csv` e semelhantes). Diagnósticos técnicos ainda podem
conter nomes de caminhos e referências a arquivos presentes nos erros.

Os selos completos são verificados localmente antes da coleta. O manifesto
do ZIP cobre somente seus membros exportados e registra o hash de cada
selo-fonte; não apresenta o selo integral como se todos os arquivos
originais estivessem no pacote. Os nomes repetidos ficam separados por etapa.
Quando H3b e H4a.1 entram juntos, o coletor exige que o perfil referencie
exatamente o selo H3b incluído. Nos modos de checagem e execução, os vínculos
dos protocolos também são comparados aos estágios de suporte verificados.

O protocolo legado de G6h.3a herda as sementes intrarrenais 42/123/2026.
O manifesto do pacote explicita que a análise capsular tem uma previsão
por imagem, semente técnica zero e leitores analisados separadamente.

## Verificação do software

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -p test_cortical_profile.py -v
.venv\Scripts\python.exe -m unittest discover -s tests -p test_cortical_validation.py -v
```

Os testes usam fixtures sintéticas e verificam contratos, metadados,
equivalência numérica, replay escalar e orquestração. Não substituem
a rodada com os exames reais ou a reprodução da cápsula em CUDA.
