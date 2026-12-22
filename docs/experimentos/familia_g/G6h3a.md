# G6h.3a — Auditoria da recuperação da cápsula renal

## Motivação

G6h.1 e G6h.2 não produziram ganho relevante de IoU cortical
na validação. Omissões extracapsulares permanecem um limite da
cascata: nenhum especialista intrarrenal pode recuperar pixels
que não chegam ao seu domínio de segmentação. Neste ensaio a
intervenção é na cápsula, não na classificação de tecidos.

## Desenho e controles

Reutiliza a rede Capsule nativa de cada fold, com os pesos
arquivados em native_capsule_01 e native_capsule_04. Verifica
a igualdade dos hashes dos pesos entre as duas pastas, os
protocolos originais e os hashes dos códigos registrados.
Usa somente as 50 imagens de validação já conhecidas e seus
leitores; não utiliza pixels de teste. Cada imagem conserva
seu fold original; a cápsula tem uma previsão por imagem,
não três previsões independentes por semente intrarrenal.

Reproduz o processamento original: CLAHE, inferência nativa,
TTA horizontal, recuperação por consistência e fallback com BN,
seguida da salvaguarda contra crescimento excessivo. Os buffers
do fallback são restaurados dos pesos antes de cada imagem.
Exige igualdade pixel a pixel com a máscara bruta arquivada
e a cápsula final native_capsule_04. Se divergir, interrompe
sem promover candidatos. CUDA necessária para o replay.

A partir da máscara final K e da probabilidade que a originou
(após fallback/guard), limita a expansão à banda externa de
raio r = clip(round(0,08 * sqrt(area(K)/pi)), 1, 16) pixels.
Compara quatro condições:

| Condição | Definição |
|---|---|
| native04 | Cápsula original congelada |
| band_only | Toda a banda geométrica, controle sem evidência de probabilidade |
| prob_035 | Acrescenta pixels na banda com probabilidade >= 0,35 e conexão 8 à cápsula |
| prob_030 | Mesmo procedimento com limiar 0,30 |

Não remove pixels da cápsula original. Cápsula vazia permanece
vazia: sem domínio confiável não há expansão. Os limiares são
uma grade exploratória, não probabilidades calibradas nem
decisão clínica. Nenhum candidato é selecionado automaticamente.

## Avaliação

Para A1 e A2 separadamente: Dice, IoU, recall e precisão
capsular; fração do córtex anotado contida na cápsula; fração
do córtex anotado recuperada pela expansão; área adicionada
dentro/fora da cápsula manual e precisão dos acréscimos.
A2 usa os 49 pares com anotações completas. As comparações
pareadas usam peso igual por exame e bootstrap de 10.000
reamostragens de exames, com cobertura comum por métrica.

A cobertura cortical é um teto geométrico para a etapa
intrarrenal, não recall cortical da rede. Pixels adicionados
não recebem rótulo cortical; não extrapola brilho ou anatomia.
Acréscimos corretos em cápsula podem conter medula ou CEC.
A expansão também pode piorar a precisão capsular; por isso
reporta o custo em falsos acréscimos. Sem ajuste de multiplicidade.

## Execução

    .venv\Scripts\python.exe -m src.segmentation.experiments.cortical_quality_audit --stage capsule

Saída results/family_g_13/: summary.csv, contrasts.csv,
addition_summary.csv, metrics.csv, replay.csv, masks/ por
condição, protocol.json e complete.json. Enviar os agregados,
protocolos e manifesto; não é necessário compartilhar as
máscaras ou imagens.

A recuperação será examinada antes de implementar G6h.3b:
reconstruir os crops e guias para uma nova cápsula e reavaliar
a rede intrarrenal congelada, incluindo descritores corticais.
Não assumir que a cobertura adicional se converte em melhoria.
O protocolo de teste independente e os checkpoints anteriores
não foram modificados. Núcleo testado sinteticamente; replay
CUDA e ensaio com o dataset real ainda pendentes.
