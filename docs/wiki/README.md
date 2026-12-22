# Wiki — Kidney

> Estado documentado a partir da branch `main` em 03/10/2026. O projeto é experimental e de pesquisa; as saídas não constituem diagnóstico clínico.

## O que é o projeto

O **Kidney** é um projeto de visão computacional aplicado à ultrassonografia renal. Seu objetivo atual não é apenas segmentar o rim, mas construir uma cadeia rastreável que permita:

1. organizar diferentes fontes de imagens renais;
2. segmentar a cápsula renal;
3. delimitar as principais estruturas intrarrenais;
4. revisar e corrigir as predições com participação humana;
5. extrair medidas quantitativas de ecogenicidade;
6. preparar uma base confiável para análises científicas posteriores.

O projeto evoluiu de experimentos isolados de segmentação para uma arquitetura em cascata, na qual cada etapa fornece contexto anatômico para a seguinte.

```mermaid
flowchart LR
    A[Fontes de dados] --> B[Engenharia de dataset]
    B --> C[Segmentação da cápsula]
    C --> D[Consenso entre modelos]
    D --> E[Curadoria humana]
    E --> F[Segmentação intrarrenal]
    F --> G[Ecogenicidade / atributos]
    G --> H[Análise exploratória]
    H --> I[Artigo / dissertação]
```

## Atualização de 22/12/2026

A investigação central é a caracterização quantitativa do córtex renal,
apoiada pela Curadoria Web e segmentação cooperativa AC-MoE.
A representação 3D é complementar. Consulte a
[consolidação das contribuições e referências](contribuicoes-e-referencias.md)
e o [protocolo H1a](../experimentos/familia_h/H1a.md).
Os resultados históricos abaixo pertencem a protocolos anteriores;
não devem ser confundidos com o split intrarrenal atual 234/50/51.

## Como ler esta wiki

A wiki foi organizada para responder perguntas diferentes sobre o projeto.

| Página | Pergunta que ela responde |
|---|---|
| [Arquitetura do pipeline](arquitetura.md) | Como todas as partes do sistema se conectam? |
| [Dados e curadoria](dados-e-curadoria.md) | De onde vêm as imagens e como uma máscara passa a ser considerada confiável? |
| [Modelos e resultados](modelos-e-resultados.md) | Quais modelos foram comparados e quais resultados já foram obtidos? |
| [Ecogenicidade](ecogenicidade.md) | Como o projeto transforma as máscaras anatômicas em medidas quantitativas? |
| [Execução e reprodutibilidade](execucao-e-reprodutibilidade.md) | Como reproduzir os principais fluxos e experimentos? |
| [Histórico metodológico](historico-metodologico.md) | Quais decisões mudaram ao longo do desenvolvimento? |
| [Roadmap e limitações](roadmap-e-limitacoes.md) | O que ainda falta validar, melhorar ou implementar? |
| [Scripts de engenharia de dataset](scripts-engenharia-dataset.md) | O que cada script de `engenharia_dataset/` lê, processa e gera? |
| [Scripts de segmentação](scripts-segmentacao.md) | Como funcionam treino, consenso, inferência, avaliação e pós-processamento? |
| [Curadoria e inferência](curadoria-e-inferencia.md) | Como a aplicação salva revisões, corrige máscaras, calcula ecogenicidade e roda nova imagem? |
| [Assistente local](../kidney-assistant.md) | Como o Qwen2.5-VL recebe o recorte da cápsula e as evidências da sessão? |
| [Reprodutibilidade e governança](../reproducibilidade-e-governanca.md) | Como validar Git LFS, CI, textos acadêmicos e o SQLite versionado? |
| [Scripts auxiliares](scripts-auxiliares.md) | Como funcionam features, classificação, figuras e benchmarks externos? |
| [Documentação técnica](documentacao-tecnica.md) | Inventário dos documentos históricos e relatórios em `docs/` |

## Eixos científicos do projeto

### 1. Segmentação da cápsula renal

A primeira tarefa é localizar o rim de maneira confiável. Essa máscara define a região de interesse para todas as etapas seguintes.

### 2. Segmentação intrarrenal

Depois de localizar o rim, o projeto tenta separar:

- `Cortex`;
- `Medulla`;
- `Central Echo Complex (CEC)`.

Essa organização anatômica permite estudar padrões internos sem misturar tecidos externos ao órgão.

### 3. Curadoria human-in-the-loop

As predições automáticas são tratadas como propostas. Especialistas ou revisores podem aceitar, corrigir ou rejeitar cada camada.

### 4. Ecogenicidade quantitativa

Com máscaras anatômicas disponíveis, o sistema mede relações de brilho entre estruturas, especialmente entre córtex e CEC.

### 5. Engenharia de dataset

O projeto mantém a proveniência das imagens, separa dados manuais de pseudo-rótulos e preserva manifestos e relatórios de auditoria.

## Estado científico resumido

### Segmentação da cápsula

A U-Net obteve no teste deduplicado de 70 imagens do kidneyUS:

- Dice: **0,9290**
- IoU: **0,8722**
- Precisão: **0,9236**
- Recall: **0,9440**

### Segmentação intrarrenal

A U-Net multiclasse obteve Dice médio de **0,7594** no teste manual de 50 imagens.

### Expansão externa

No recorte consolidado utilizado no artigo:

- 4.479 imagens externas MONAI;
- 3.534 pseudo-máscaras renais candidatas geradas pela U-Net;
- todas permanecem conceitualmente separadas da referência manual.

### Consenso entre modelos

U-Net e DeepLabV3 são usadas em conjunto para estimar estabilidade da predição. O consenso ajuda a ordenar a fila de revisão, mas não equivale a validação humana.

### Ecogenicidade

A análise quantitativa trabalha com a imagem original, sem CLAHE, e utiliza comparação local entre córtex e CEC.

## Regra metodológica mais importante

> Uma pseudo-máscara não se torna `ground truth` apenas porque o modelo apresentou alta confiança ou porque dois modelos concordaram.

Confiança, morfologia e consenso são usados para priorização. A entrada em uma base curada exige revisão humana quando o dado será tratado como referência confiável.

## Componentes do repositório

| Caminho | Papel |
|---|---|
| `src/segmentation/` | Segmentação, avaliação, consenso e experimentos |
| `engenharia_dataset/` | Construção, conversão, expansão e divisão de datasets |
| `curadoria_web/` | Aplicação de revisão, correção, inferência e ecogenicidade |
| `models/` | Checkpoints e metadados |
| `results/` | Resultados experimentais e auditorias |
| `docs/` | Documentação técnica e decisões metodológicas |
| `docs/wiki/` | Visão consolidada e navegável do projeto |
| `artigo/artigo_base/` | Documento canônico da extensão atual |
| `artigo/SBBD_2026___Jefferson/` | Versão histórica do artigo SBBD |
| `config/` | Fontes externas e configurações |
| `run_pipeline.py` | Runner simplificado do eixo de atributos/classificação |

## Relação entre wiki e documentação técnica

A wiki é uma camada de orientação. Ela explica o papel de cada componente e conecta os documentos detalhados, sem substituí-los.

A wiki agora absorve também o comportamento do código. As páginas [Scripts de engenharia de dataset](scripts-engenharia-dataset.md), [Scripts de segmentação](scripts-segmentacao.md), [Curadoria e inferência](curadoria-e-inferencia.md) e [Scripts auxiliares](scripts-auxiliares.md) descrevem entradas, processamento, saídas, parâmetros e papel de cada componente. O [índice de documentação técnica](documentacao-tecnica.md) permanece como registro dos relatórios históricos em `docs/`.

## Para quem chega agora

A leitura recomendada é:

1. esta página;
2. [Arquitetura do pipeline](arquitetura.md);
3. [Dados e curadoria](dados-e-curadoria.md);
4. [Modelos e resultados](modelos-e-resultados.md);
5. [Ecogenicidade](ecogenicidade.md);
6. [Histórico metodológico](historico-metodologico.md);
7. [Scripts de engenharia de dataset](scripts-engenharia-dataset.md);
8. [Scripts de segmentação](scripts-segmentacao.md);
9. [Curadoria e inferência](curadoria-e-inferencia.md);
10. [Scripts auxiliares](scripts-auxiliares.md);
11. [Histórico metodológico](historico-metodologico.md);
12. [Roadmap e limitações](roadmap-e-limitacoes.md).

Assim é possível entender primeiro o desenho geral, depois os experimentos e, por fim, as decisões científicas que ainda estão em aberto.
