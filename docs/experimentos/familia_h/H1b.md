# H1b — Efeito da cooperação sobre a caracterização cortical

## Pergunta

Os pequenos ganhos de segmentação do G6g reduzem os erros de intensidade,
textura e área do córtex? As omissões afetam desproporcionalmente os pixels
mais claros da referência? H1b precede qualquer novo treinamento G6h.
A família R permanece complementar e não participa deste experimento.

## Evidência anterior

G6g concluído: 49 pares, 39 exames, sementes 42/123/2026, consenso suave.
IoU cortical/média das estruturas, em %: G3b 42,532/55,189;
G6g_none 43,183/55,592; G6g_mean 43,209/55,663;
G6g_individual 43,295/55,694. Na IoU média, individual vs G3b
+0,504 p.p. (IC exploratório 95% [0,111; 0,975]); individual vs none
+0,102 [0,022; 0,199]; individual vs mean +0,031 [-0,013; 0,080].
Não há evidência conclusiva de superioridade individual sobre mean
na métrica primária anterior. Os IC são reportados pelo runner G6g,
não recalculados aqui a partir de métricas individuais.

H1a concluído: hashes de errors.csv e summary.csv correspondem ao
protocolo recebido. Na amostra comum de 49 imagens e 39 exames, sem
erosão, MAE G3b médio dos dois leitores vs A2-A1:
intensidade média 4,839 vs 5,247; P90 6,765 vs 6,474;
desvio padrão 3,613 vs 2,826; área 4100,903 vs 4097,465 pixels.
Viés G3b médio dos dois leitores: média -1,600; P90 -3,671;
desvio -2,224; área -1392,862 pixels. Os MAE foram reproduzidos
com o novo agregador a partir do CSV de erros H1a, sem imagens.
Diferenças próximas da variabilidade humana não provam equivalência.
A hipótese de omissão seletiva de regiões claras precisa de análise.

## Desenho H1b

- G3b e os três braços treinados G6g_none, G6g_mean e G6g_individual
  congelados. Três sementes, 50 imagens/40 exames A1 e 49 pares/39
  exames A2. Nenhum teste novo, seleção de pesos ou treinamento.
- Reutiliza a implementação H1a integral, ROI cortical (rótulo 1),
  escala de cinza original de 8 bits, sem CLAHE ou resize. As referências
  não são cortadas pela cápsula prevista. Erosão 0 e 1 pixel.
- Confere a partição original, hashes e saídas H1a, arquivos selados
  de contexto e dos nove runs G6g, pesos, época, métricas de segmentação
  A1/A2/soft e hashes das máscaras G3b. Reproduz todos os erros H1a
  antes de publicar os resultados. O contrafactual individual_as_mean
  não entra porque suas máscaras não foram exportadas no G6g.
- Comparações prioritárias exploratórias: MAE da intensidade média e
  P90 sem erosão, G6g vs G3b e individual vs mean/none. Outros
  atributos e erosão são análises secundárias. Nenhuma margem de
  equivalência clínica foi estabelecida.
- matched_summary.csv: em cada atributo, mesma interseção de imagens
  válidas para todos os modelos, sementes e leitores. Calcula o módulo
  de cada erro antes de promediar sementes/leitores. Média por imagem
  e por exame (peso igual), comparação humana A2-A1 no mesmo conjunto.
  summary.csv preserva as comparações por leitor e cobertura próprias.
- contrasts.csv: diferenças pareadas de MAE (modelo menos controle,
  negativo favorece o modelo). IC percentil exploratório com 10.000
  reamostragens de exames e seed 2026; sem ajuste de multiplicidade.
  Não interpretar comparação com A2-A1 como teste de equivalência.

## Diagnóstico espacial

Para cada leitor e máscara automática, contabiliza interseção cortical,
omissões internas e externas à cápsula prevista, rótulo previsto das
omissões e acréscimos relativos à anotação (outro tecido anotado,
desconhecido dentro da cápsula manual, exterior à cápsula manual).
Zero dentro da cápsula manual não é considerado tecido negativo certo.

Define pixels de intensidade elevada como aqueles do próprio córtex
do leitor com cinza >= P90 desse córtex, inclusive empates; podem
representar mais de 10% dos pixels. Compara recall desse grupo com
os demais, e média/desvio dos pixels omitidos e preservados (mínimo
32 pixels por grupo). É uma estratificação descritiva relativa à
imagem; não é limiar clínico, probabilidade de fibrose nem regra de
treinamento. Quando o grupo não existe, resultado ausente, não zero.
Em spatial_summary.csv e spatial_contrasts.csv usa casos válidos
comuns a todos os modelos/sementes, separados por leitor, média
por exame e bootstrap pareado. spatial.csv preserva as contagens e
medidas por caso para auditoria. Frações de omissão usam toda a
referência cortical como denominador.

## Execução

    git pull --ff-only origin main
    .venv\Scripts\python.exe -m pytest tests/test_h1b.py -q
    .venv\Scripts\python.exe -m src.segmentation.experiments.h1b_cortical_audit

CPU. Usa dependências e resultados existentes em family_h_01,
family_g_03, family_g_10 e native_capsule_04. Preservar os arquivos
selados completos (inclusive resume.pth) e os outputs do H1a. Não
é necessário rodar G6g de novo se esses arquivos estiverem completos.
As tabelas são publicadas atomicamente em results/family_h_02/;
não sobrescreve saída existente. Para repetir usar --output com
um novo caminho. Se faltar arquivo ou hash divergir, investigar,
não desabilitar a auditoria.

Enviar matched_summary.csv, contrasts.csv, summary.csv,
spatial_summary.csv, spatial_contrasts.csv e protocol.json.
Se for necessária investigação por caso, spatial.csv e errors.csv,
após conferir a anonimização. Não publicar imagens ou checkpoints.
Seis testes sintéticos passaram; também foi conferida a agregação
sobre os erros reais H1a recebidos, para G3b e leitores. O runner
foi compilado, mas a execução integrada com todos os arquivos
G6g/imagens reais ainda depende da máquina do pesquisador.

## Decisão após resultados

Avaliar se o ganho geométrico é acompanhado de menor erro de média,
P90 e heterogeneidade, sem piora relevante na cobertura e interfaces.
Usar o diagnóstico espacial para decidir G6h: revisar a cápsula se
a omissão for principalmente extracapsular; refinar a segmentação
interna se predominar dentro da cápsula. Não impor córtex escuro nem
usar intensidade elevada como critério de exclusão. A seleção será
exploratória e precisará de nova avaliação independente. H2 e H3
seguem após essa auditoria; nenhuma medida isolada confirma fibrose.
Referências metodológicas: Haralick1973, Zwanenburg2020IBSI,
BlandAltman1986, Manley2001, Moghazi2005 e G6g.md.

## Resultados recebidos e decisão

H1b concluído em desenvolvimento: G6g_individual vs G3b reduz
MAE da média de 4,839 para 4,764 e P90 de 6,765 para 6,611,
sem IC conclusivo. Recall de pixels claros (P90 de cada leitor)
54,27% A1/40,39% A2, inferior ao dos demais pixels
66,66%/63,54%. Omissões internas 23,15%/21,79%, externas
11,50%/17,10% da referência (A1/A2). O detalhamento por rótulo
previsto depende de spatial.csv. Ver [G6h.1](../familia_g/G6h1.md)
para auditoria local e supervisão parcial controlada, com H1c.
