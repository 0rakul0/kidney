# G6h.3b — Propagação da cápsula para a segmentação e o perfil cortical

## Objetivo

Medir se a cobertura recuperada pelas cápsulas da G6h.3a melhora a segmentação intrarrenal e os 41 descritores da H4a.1. A comparação usa modelos congelados e mantém a cápsula `native04` como controle.

O experimento responde a uma pergunta sobre o pipeline computacional: quando a entrada anatômica muda, como mudam os rótulos internos e os erros dos descritores? Não produz rótulos clínicos nem escolhe automaticamente um modelo.

## Desenho fixado

| Componente | Política |
| --- | --- |
| Cápsulas | `native04`, `prob_035`, `prob_030` e `band_only`; máscaras seladas da G6h.3a. |
| Modelos internos | `G3b`, `G6g_none`, `G6g_mean`, `G6g_individual`. |
| Sementes | 42, 123 e 2026; réplicas de treinamento, sem aumentar o número de exames. |
| Referências | A1: 50 imagens/40 exames; A2: 49 imagens/39 exames. |
| Pesos | Checkpoints existentes, sem novo treinamento ou promoção. |
| Inferência | A cápsula candidata alimenta os componentes que dependem dela; os pixels novos são reclassificados. |
| Geometria da medição | Setores e escala de pareamento derivados de `native04`, compartilhados por candidatos e leitores. |
| Intensidade dos descritores | Imagem original em escala de cinza; preserva as fórmulas e erosões da H4a.1. |
| Saída científica | `results/family_g_14`, separada dos resultados anteriores. |

`band_only` é o controle geométrico. Os contrastes devem identificar, dentro de cada modelo interno, os candidatos contra `native04` e a diferença direta entre os limiares 0,30 e 0,35. Nenhum contraste representa uma avaliação independente de teste: a coorte de desenvolvimento já foi reutilizada, e o protocolo registra essa condição.

O painel completo tem 16 combinações de modelo e cápsula. Com três sementes e
50 imagens, são 2.400 inferências internas, incluindo 600 reproduções de
`native04`. Os 99 perfis de referência humana são calculados uma vez, resultando
em 2.499 linhas de perfil. Essas repetições computacionais não aumentam a coorte
de 40 exames.

### Por que fixar a geometria dos descritores?

Os setores da H3a e o pareamento próximo em altura da H2b dependem da cápsula. Alterar a cápsula de medição em cada braço mudaria simultaneamente a segmentação e o alvo espacial, inclusive os descritores dos leitores. A comparação principal mantém esse sistema de medição fixo para atribuir as diferenças às novas segmentações.

Essa decisão não congela os componentes anatômicos que alimentam a rede. A inferência recebe a cápsula candidata nos pontos apropriados; apenas a referência geométrica das medidas comparadas permanece comum.

Os guias de sete canais e os contextos de quatro valores são reconstruídos com
o mesmo atlas e os mesmos doadores de treino. A consulta usa somente sua imagem
e sua cápsula; as anotações de validação não entram nessa reconstrução. O backend
mantém uma base e, quando necessário, um adaptador na GPU. Um cache novo por
execução permite reutilizar os guias/contextos entre modelos e sementes; esse
cache permanece na saída local selada e não entra no pacote reduzido.

## Requisitos e reprodução da referência

A execução usa o dataset e os checkpoints existentes em `D:\kidney`, além das pastas completas da G6h.3a e H4a.1. O ZIP reduzido enviado para análise não substitui essas pastas: ele omite máscaras, pesos e tabelas individuais.

Antes de aceitar os candidatos, o produtor deve reproduzir as predições `native04` dos quatro modelos internos e das três sementes. A publicação é bloqueada se uma máscara de referência não coincidir exatamente com o arquivo histórico ou se o perfil de referência não for reproduzido segundo a tolerância registrada no protocolo.

O resumo de reprodução tem 12 linhas, uma por modelo interno/semente. Cada linha registra 50 imagens, 50 máscaras coincidentes e 50 perfis reproduzidos. As referências A1/A2 e as verificações detalhadas ficam nos arquivos locais do produtor.

CUDA é necessária para uma execução científica nova. Uma saída completa já existente pode ser verificada e coletada sem nova inferência. O modo de coleta não importa bibliotecas de imagem ou PyTorch.

## Execução no Windows

Na raiz do projeto:

```powershell
cd D:\kidney
.\.venv\Scripts\python.exe validar_propagacao_capsular.py
```

No PyCharm, executar o mesmo arquivo sem argumentos inicia a rodada. O script usa a raiz do projeto independentemente do diretório de trabalho configurado na IDE.

Para conferir as fontes e dependências antes da inferência:

```powershell
.\.venv\Scripts\python.exe validar_propagacao_capsular.py --check-only
```

Para reunir novamente os agregados de uma execução completa:

```powershell
.\.venv\Scripts\python.exe validar_propagacao_capsular.py --collect-only
```

A coleta dispensa o dataset e CUDA, mas precisa das saídas locais completas da G6h.3b, G6h.3a e H4a.1, além dos arquivos de código cujos hashes foram registrados. Ela verifica a integridade dos resultados e sua correspondência de origem; não repete a rede.

## Resultados e diagnóstico

Cada chamada cria uma pasta em `results/capsule_propagation_validation/<rodada>`:

- `execution.log`: andamento e mensagens da chamada.
- `preflight.json`: dependências e fontes conferidas; no modo de coleta, ambiente e arquivo científico permanecem vazios por definição.
- `run_report.json`: estado da etapa, duração da chamada e resultado da coleta.
- `capsule_propagation_bundle.zip`: criado após uma saída científica completa ser verificada.

O pacote reduzido contém os seguintes agregados da G6h.3b, seu protocolo, os protocolos das duas fontes e os diagnósticos:

| Arquivo | Conteúdo |
| --- | --- |
| `overlap_summary.csv` | Médias das medidas de sobreposição e omissão. |
| `overlap_contrasts.csv` | Diferenças pareadas de segmentação entre os braços. |
| `matched_summary.csv` | Erros dos descritores nos casos comuns da comparação. |
| `contrasts.csv` | Diferenças pareadas de erro dos descritores. |
| `coverage.csv` | Disponibilidade operacional dos perfis. |
| `feature_coverage.csv` | Disponibilidade por descritor, modelo e semente. |
| `feature_dictionary.csv` | Campos, unidades, origem e erosão dos descritores. |
| `change_summary.csv` | Mudanças dos rótulos e composição das regiões acrescentadas. |
| `change_contrasts.csv` | Contrastes das mudanças registradas. |
| `replay_summary.csv` | Contagem das reproduções de referência exigidas para finalizar a etapa. |

O `bundle_manifest.json` é específico do pacote reduzido. O hash do `complete.json` da saída completa identifica a fonte; ele não é usado como se fosse um manifesto dos poucos arquivos exportados.

Imagens, máscaras, checkpoints, caches e tabelas por imagem permanecem fora do ZIP. As saídas locais completas continuam disponíveis para examinar casos individuais.

### Estados possíveis

| Estado | Interpretação |
| --- | --- |
| `ready` | Pré-requisitos conferidos em `--check-only`; inferência ainda não executada. |
| `completed` | Nova saída produzida e verificada. |
| `verified` | Saída completa existente verificada; não implica novo replay CUDA. |
| `pending_cuda` | Fontes disponíveis, mas execução nova requer CUDA. |
| `blocked_inputs` | Dependência, fonte ou checkpoint pendente. |
| `incomplete_output` | Pasta `.building` encontrada e preservada. |
| `missing_output` | Coleta solicitada antes de existir saída completa. |
| `failed` | Verificação ou execução falhou; consultar a exceção no relatório. |

O código de saída é zero para `ready`, `completed` ou `verified` sem falha de coleta. Outros estados retornam 2. O script preserva resultados completos e parciais. Se houver uma pasta `.building`, primeiro verifique se outra execução ainda está ativa; após encerrá-la, mantenha ou renomeie a pasta parcial antes de repetir a rodada.

## Leitura científica

Uma cápsula maior pode incluir córtex anotado e, ao mesmo tempo, regiões externas ou outros tecidos. Por isso, a comparação acompanha segmentação, composição dos pixels acrescentados, disponibilidade dos atributos e seus erros. Pixels em regiões sem anotação devem permanecer identificados como desconhecidos; não são automaticamente classificados como erro anatômico confirmado.

Os erros absolutos são calculados antes de agregar sementes e leitores, e os exames recebem peso igual. Os contrastes usam casos pareados e registram quantos casos foram elegíveis; maior disponibilidade não deve ser confundida com menor erro. Os intervalos são exploratórios, sem ajuste de multiplicidade.

O perfil mantém 32 descritores com erosão zero e nove descritores relativos com erosão de um pixel. Diferenças em medidas percentuais são expressas em pontos percentuais. Os 41 atributos são descritores da imagem e da segmentação, sem conversão automática em um escore de fibrose.

## Validação do código

Na implementação inicial, 65 testes sintéticos passaram: 25 de medidas e
estatística, 16 do backend com operações de rede simuladas, oito de integração
do produtor e 16 de execução/coleta. A integração exercita 192 chamadas simuladas
de inferência e compara os perfis com as fórmulas legadas reais em NumPy/SciPy.

Os testes do runner verificam a preservação das saídas, o bloqueio sem CUDA,
os vínculos entre fontes, a reprodução exigida e a exclusão de imagens/pesos do
pacote. Esses testes não executam as redes reais e não constituem resultado
científico do dataset. O diagnóstico local sem os dados e sem PyTorch/OpenCV
retornou `blocked_inputs`, conforme esperado.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_capsule_propagation*.py" -v
```

As verificações numéricas e do produtor estão nos testes específicos da propagação. A execução com o dataset, os arquivos históricos e CUDA deve ser confirmada na máquina do projeto.
