# H3a — Mapeamento espacial do córtex no plano observado

## Objetivo

Investigar se o modelo preserva a distribuição regional da intensidade,
heterogeneidade e área cortical, além das medidas globais.
Este é o primeiro mapa quantitativo 2D, não mapa de fibrose nem
reconstrução tridimensional. A família R não participa.

## Geometria e descritores

Usa o eixo maior PCA da cápsula prevista, no plano original.
Orientação determinística: componente de maior módulo positivo.
Divide o intervalo de projeção da cápsula em três terços
geométricos de comprimento igual. Usa a mesma partição para
todas as máscaras manuais e automáticas da imagem; pixels de
referência cortical além do intervalo entram no terço extremo
mais próximo. Dessa forma não exclui erros de cápsula da análise.
Não são polos anatômicos superior/inferior confirmados e não
se deve comparar a posição física dos terços entre pacientes
sem orientação clínica. Geometria insuficiente: <32 pixels,
anisotropia PCA <1,1, extensão <6 px ou matriz degenerada;
regiões indisponíveis, sem substituição por eixo arbitrário.

Em cada terço, mede área em pixels, fração da área cortical total,
média, P90, desvio padrão, entropia e contraste GLCM, usando a
mesma função e condições do H1. As demais estatísticas do H1
também são exportadas em regions.csv. Sem erosão; área zero
não significa intensidade zero. Menos de 32 pixels: atributos
de intensidade ausentes; textura exige suporte de pares conforme
H1. Imagem original uint8, sem CLAHE ou resize nas medidas.
Primários exploratórios: média e P90 regionais. Compara G3b e
os três G6g, 50 A1/49 pares, três sementes, peso igual por exame,
MAE e contrastes em casos completos, IC bootstrap 10.000 exames.
A cobertura de cada terço deve acompanhar seus resultados.
Não seleciona modelos ou afirma equivalência humana.

## Visualização

preview.png mostra imagem original, terços geométricos sobre o
córtex previsto e mapa de intensidade apenas no córtex,
escala Viridis fixa 0–255; fora da máscara em cinza neutro.
Primeira imagem com geometria válida na ordem do nome,
G6g_individual seed42. Redimensionamento somente de exibição.
Mapa de intensidade, não de doença, probabilidade, espessura
ou fibrose. Não extrapola pixels para fora do corte ou preenche
regiões não observadas. Arquivo local de pesquisa; não publicar
a imagem sem revisar anonimização e permissão.

## Execução

    .venv\Scripts\python.exe -m src.segmentation.experiments.cortical_next_audit --stage h3
    Start-Process .\results\family_h_05\preview.png

CPU, independente dos caches G6h1 e dos resultados H2b.
Saída results/family_h_05/: regions.csv, geometry.csv, errors.csv,
matched_summary.csv, contrasts.csv, protocol.json e complete.json;
preview.png se houver geometria válida. Enviar os agregados,
geometry.csv, protocol.json, complete.json e, se autorizado,
preview.png. Testes sintéticos de partição, inclusão da referência
extracapsular, geometria degenerada e mapa passaram.
Execução com imagens reais ainda pendente.

## Resultado real — desenvolvimento

No contraste G6g_individual vs G3b, os MAE regionais de P90
diminuíram em 0,663 e 0,212 níveis de cinza nos terços 1 e 3
(IC95% [-1,153; -0,237] e [-0,368; -0,074]); terço 2
sem ganho conclusivo. Sem ajuste para comparações múltiplas.
Somente 30/49 pares com suporte válido simultâneo nos três
terços para as medidas de intensidade em questão.
A imagem preview recebida evidencia a necessidade de mostrar
a extensão omitida, não apenas o córtex previsto.
Ver [H3b](H3b.md) e [H4a](H4a.md).
