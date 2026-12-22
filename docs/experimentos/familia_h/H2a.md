# H2a — Ecogenicidade relativa e comparação pareada por linhas

## Pergunta científica

As máscaras automáticas permitem reproduzir a relação de intensidade
entre córtex e outras estruturas renais? Este experimento não mede
fibrose, não exige segmentação perfeita, e não depende de 3D.

Referências já presentes na bibliografia canônica:
Manley2001 (DOI 10.1016/S0272-6386(01)80118-9), quantificação
córtex/fígado e dependência de aquisição/diurese;
Beutler2024SRI (DOI 10.1097/RUQ.0000000000000646), razão
córtex/baço; Moghazi2005 (DOI 10.1111/j.1523-1755.2005.00230.x),
associação histológica inespecífica; ONeill2014RenalRelevantRadiology
(DOI 10.2215/CJN.03170313), limites da interpretação ultrassonográfica.
As razões internas deste ensaio não são índices hepatorrenal ou
esplenorrenal, e não têm limiar clínico validado. Fígado/baço ficam
para uma etapa posterior com máscaras qualificadas e controle de
aquisição. Não inferir que esses órgãos estão visíveis.

## Desenho

G3b, G6g_none, G6g_mean e G6g_individual congelados (42,123,2026),
50 imagens/40 exames A1 e 49 pares/39 exames A2. G6h1 não promovido.
Usa apenas a validação anterior e verifica hashes dos manifestos,
imagens, anotações, máscaras e arquivos selados H1a/H1b/G6g.
Não lê pixels de teste, não treina nem seleciona checkpoints.

Comparações: córtex/CEC e córtex/medula, separadamente. Cinza uint8
original, resolução nativa, sem CLAHE, resize ou normalização por
ROI. Rótulos 1,2,3; zero não entra nas medidas. Erosão 3x3 (1 pixel)
como primária; sem erosão como sensibilidade.

Duas abordagens:
1. global: médias dos pixels de cada máscara inteira após erosão.
2. matched_rows: seleciona linhas de imagem com ao menos 3 pixels
   de cada tecido, mínimo 8 linhas e soma de pesos >=32. Em cada
   linha y, calcula média cortical C_y e média da referência R_y,
   com todos os pixels daquele tecido. Peso comum w_y = min(n_C,y,
   n_R,y). Calcula C = sum(w_y*C_y)/sum(w_y) e R analogamente.
   Assim ambas médias usam a mesma distribuição de pesos verticais.
   A soma de pesos é suporte efetivo, não contagem de pares
   pixel a pixel. Reporta fração do tecido representada pelo suporte.

Essa segunda abordagem é uma extensão experimental do pareamento
por posição já utilizado na Curadoria Web. Não substitui as ROIs
circulares revisadas da interface; não afirma pareamento físico
de profundidade. Ultrassom setorial/curvilíneo, posição do transdutor,
orientação, ganho, TGC, atenuação, compressão, hidratação e artefatos
podem modificar brilho. Não há correção calibrada desses fatores
com os PNG disponíveis. Não selecionar regiões pela intensidade.

## Descritores e disponibilidade

- ratio_pct = 100*C/R quando R >= 1 nível de cinza;
- difference_gray = R-C;
- contrast_pct = 100*(R-C)/(R+C) quando R+C > 0.
- Área mínima 32 pixels por tecido, após erosão. Sem suporte de
  linhas ou denominador adequado, medida ausente; nenhuma imputação
  ou fallback automático para global. A diferença ainda é definida
  se R=0 e há suporte suficiente. Limiares operacionais, não clínicos.
- Razão 100 indica médias iguais; >100 indica córtex mais claro
  que a referência naquele conjunto de pixels, não diagnóstico.
- Contrastes e erros em unidades de cinza ou pontos percentuais,
  conforme o descritor.

Primários exploratórios: ratio_pct matched_rows, erosão 1, para
as duas comparações anatômicas. Restantes são análises secundárias.
MAE e viés por leitor, sementes pareadas e peso igual por exame.
matched_summary e contrasts exigem mesmos casos válidos nos
quatro modelos e dois leitores por atributo/método/erosão.
MAE calculado antes de promediar leitores e sementes. A2-A1
é comparação descritiva de variabilidade humana, não equivalência.
Bootstrap de 10.000 reamostragens por exame, sem ajuste múltiplo.
A cobertura é parte do resultado: não comparar MAE entre métodos
com amostras distintas como se fossem idênticas. Mesmo com amostra
comum, global e matched_rows estimam grandezas de suporte diferente.

## Execução e saídas

    git pull --ff-only origin main
    .venv\Scripts\python.exe -m pytest tests/test_g6h2_h2.py -q
    .venv\Scripts\python.exe -m src.segmentation.experiments.h2_relative_audit

CPU; usa as máscaras arquivadas, não requer novo treino ou dataset.
Requer family_h_01, family_h_02, family_g_03, family_g_10 e
native_capsule_04 completos. Publica atomicamente results/family_h_03/.
Se já existir, verifica protocolo e selo; para outra execução,
usar --output. Preservar os diretórios anteriores.

features.csv: intensidades, áreas e suporte por caso/tecido/método.
errors.csv: erros individuais por leitor. summary.csv: MAE por leitor.
matched_summary.csv: MAE/viés dos mesmos casos. contrasts.csv:
delta MAE pareado (negativo favorece modelo). coverage.csv: status
de disponibilidade por modelo/semente. protocol.json e complete.json:
rastreabilidade. Enviar matched_summary.csv, contrasts.csv,
summary.csv, coverage.csv e protocol.json. Se necessário,
features.csv e errors.csv com identificadores anonimizados.

Quatro testes sintéticos do núcleo passaram (pareamento, exclusão
de fundo, falta de suporte, denominador nulo, erosão e validação).
O runner foi compilado; a execução integrada no dataset real está
pendente. Resultados são exploratórios, sem prova de associação
com fibrose. H3 investigará a distribuição espacial cortical 2D,
qualidade de aquisição e heterogeneidade, sem exigir a família R.

## Resultado real recebido

Razão pareada com erosão 1: cobertura comum 18/49 córtex/CEC
e 48/49 córtex/medula. MAE G6g_individual 8,407/13,391 p.p.;
entre leitores 11,001/15,851 p.p., sem prova de equivalência.
Na amostra comum a global e pareado, MAE global 4,945/12,576
e viés global -2,309/-4,585 vs pareado -0,562/+0,857 p.p.
O pareamento reduz viés, não MAE. Preservar ambos. A auditoria
recebida reproduziu os agregados, mas o complete.json do H2a
não foi enviado; o H2b confere o selo local antes de medir.
Ver [H2b](H2b.md).
