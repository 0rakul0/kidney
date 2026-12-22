# H2b — Pareamento adaptativo por linhas próximas

## Motivação

H2a global cobriu 49/49 pares; pareamento exato com erosão 1:
córtex/CEC 18/49 e córtex/medula 48/49 casos comuns. MAE
pareado do G6g_individual 8,407 e 13,391 p.p., respectivamente;
discrepância A2-A1 11,001 e 15,851 p.p. Na mesma amostra de cada
comparação, MAE global do G6g foi 4,945 e 12,576 p.p. O pareamento
reduziu a magnitude do viés mas não o MAE; métodos estimam
grandezas de suporte diferente. H2b investiga cobertura sem
escolher regiões pelo brilho.

## Método

Preserva global e matched_rows do H2a. Acrescenta near_02 e
near_05: deslocamento vertical máximo em pixels igual a
floor(0,02*altura_da_capsula_prevista) e
floor(0,05*altura_da_capsula_prevista), respectivamente.
A cápsula prevista, comum a todos os leitores e modelos da imagem,
é a referência geométrica, inclusive para máscaras manuais.
Não assume altura física calibrada.

Para cada tecido, conta pixels por linha após erosão 3x3.
Linhas com menos de 3 pixels do tecido não fornecem capacidade.
Primeiro aloca capacidade comum nas mesmas linhas; depois processa
deslocamentos crescentes (empate: negativo, positivo).
Em cada par de linhas, transfere o mínimo das capacidades
remanescentes. Não reutiliza capacidade já alocada. A média de
cada tecido é ponderada pelo suporte alocado a cada uma de
suas linhas; usa a média de todos os pixels do tecido na linha,
não um pareamento de pixels individuais. É heurística gulosa
determinística, não fluxo máximo ou solução ótima de transporte.
O suporte alocado não diminui quando a tolerância aumenta.
Registra suporte, número de linhas distintas, fração representada,
deslocamentos médio absoluto, médio assinado e máximo em pixels.
Exige >=32 pixels por tecido, >=8 linhas distintas em cada tecido
e peso >=32. Cápsula vazia: método adaptativo indisponível.
Sem imputação; razão indisponível quando média da referência <1.
Mantém diferença e contraste quando definidos.

Primário exploratório: near_02, razão de intensidade, erosão 1;
near_05 e erosão 0 como sensibilidade. Sem escolher tolerância
automaticamente pelos resultados. Mantém os quatro modelos
G3b/G6g_none/G6g_mean/G6g_individual, três sementes, 50 imagens
A1 e 49 pares. Reproduz todas as linhas e campos do H2a antes
de publicar. Compara MAE e viés por leitor e casos comuns como
no H2a. method_contrasts.csv compara diferenças de MAE em
interseções específicas de métodos para o mesmo modelo,
com os dois leitores e todas as sementes válidos, peso igual
por exame e 10.000 reamostragens. Esses subconjuntos podem
diferir das comparações entre modelos de matched_summary.csv.
Diferença negativa favorece candidato; não prova equivalência.
Cobertura e deslocamento são parte do resultado.

Coordenada vertical é apenas proxy, especialmente em ultrassom
setorial. Ganho, TGC, profundidade acústica e compressão não
foram calibrados. Não afirmar correção de atenuação nem associação
com fibrose. Referências Manley2001, Beutler2024SRI, Moghazi2005
e ONeill2014RenalRelevantRadiology já registradas no H2a.
Pareamento adaptativo é proposta experimental do projeto.

## Execução

    .venv\Scripts\python.exe -m src.segmentation.experiments.cortical_next_audit --stage h2b

CPU. Requer H1a/H1b, H2a selado e máscaras originais.
Saída results/family_h_04/: features.csv, errors.csv, summary.csv,
matched_summary.csv, contrasts.csv, method_contrasts.csv,
coverage.csv, protocol.json e complete.json. Enviar
matched_summary.csv, contrasts.csv, method_contrasts.csv,
coverage.csv, features.csv, protocol.json e complete.json.
Testes sintéticos cobrem limites de capacidade, deslocamento,
suporte recuperado, intensidade constante, exclusão de fundo
e comparação em casos comuns. Execução real ainda pendente.

## Resultado real — desenvolvimento

Cobertura comum em 49 pares, erosão 1: córtex/CEC
global 49, matched_rows 18, near_02 18, near_05 21;
córtex/medula global 49, demais métodos 48. No G6g_individual,
para medula, near_05 MAE 12,386 vs matched_rows 13,391
p.p. O contraste em casos comuns near_05 menos matched_rows
teve IC95% [-1,883; -0,261] p.p., exploratório.
O método global permanece candidato principal para CEC;
near_05 complementar para medula, não seleção clínica.
Ver [H4a](H4a.md).
