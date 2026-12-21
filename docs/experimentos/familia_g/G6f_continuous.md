# G6f.1 / G6f.2 — guia anatômico contínuo

## Motivação

No G6f, os critérios discretos de proximidade do CEC e cobertura
periférica produziram uma única categoria ambígua. A auditoria das
234 imagens de treinamento mostrou cobertura periférica incompleta
e variabilidade dos descritores do CEC. Na referência A1, q05 da
profundidade normalizada variou aproximadamente de 0,058 a 0,519,
e a área relativa do CEC, de 0,075 a 0,499. Portanto, a nova
hipótese usa medidas contínuas sem exigir categorias de corte.
Não se trata de reconstrução 3D, identificação do plano do transdutor
ou confirmação clínica de continuidade cortical.

## G6f.1 — descritores e estimação

O vetor de referência tem oito descritores, extraídos das máscaras
nativas de cada leitor, usando sua cápsula manual:

1. Percentil 5 da distância dos pixels do CEC até a borda da cápsula.
2. Área relativa do CEC (pixels do CEC / pixels da cápsula).
3. Excentricidade: distância entre centroides do CEC e da cápsula.
4. Profundidade média do CEC.
5. Cobertura cortical periférica confirmada.
6. Cobertura cortical periférica possível.
7. Fração do CEC confirmadamente encerrada pelo córtex digital.
8. Fração do CEC possivelmente encerrada pelo córtex digital.

As distâncias são normalizadas pelo raio equivalente sqrt(area/pi).
A faixa periférica tem largura de 0,08 do raio equivalente, com
mínimo de um pixel. Para a cobertura e o encerramento, o limite inferior
considera apenas córtex anotado; o superior considera também os
pixels desconhecidos (classe 0 dentro da cápsula) como potencialmente
corticais. Não se altera nenhuma anotação. O encerramento usa
conectividade 4 do complemento e 8 do córtex, sem fechamento
morfológico. Os limites são de possíveis completamentos da anotação
digital, não intervalos de confiança nem limites garantidos da
anatomia verdadeira. A cobertura incompleta pode gerar intervalos
muito amplos. A média dos descritores A1/A2 é a referência quando
ambos estão completos, com fallback A1 quando A2 é incompleto.

A consulta utiliza apenas a imagem e a cápsula prevista. Recupera
até 12 vizinhos de exames distintos, usando as mesmas similaridades
de forma, textura normalizada e alongamento do Multi-Atlas original.
Os descritores são estimados pela média ponderada dos vizinhos
(softmax da similaridade, temperatura 0,06). O desvio ponderado
é registrado como dispersão, sem alegação de calibração da incerteza.
A referência simples é a média dos descritores dos exames elegíveis,
com peso total igual por exame. Menos de cinco vizinhos aciona fallback
à média e desativa a nova seleção de atlas.

Consultas de treino excluem o exame e o fold inteiro da consulta.
Consultas de validação usam apenas doadores de treino. O método é
condicionado à cadeia OOF de cápsula existente, não uma validação
aninhada de todos os modelos upstream. As máscaras de consulta são
usadas somente na auditoria dos resultados, não para selecionar
doadores ou estimar os descritores.

Relatório: MAE, RMSE e Spearman, referência média elegível,
diferença pareada de MAE com IC95% bootstrap por exame, e
concordância entre leitores. Os oito descritores são auditados;
a seleção seguinte usa somente os três primeiros, por serem medidas
de organização do CEC. Excentricidade ainda é uma hipótese exploratória.

## G6f.2 — seleção adaptativa de atlas

Três variantes com o mesmo orçamento de até três doadores de exames
distintos:

- G3b: seleção original k=3.
- G6f2_mean: reordenação usando a média dos descritores dos exames
  elegíveis, controle da preferência anatômica média.
- G6f2_continuous: reordenação usando a estimativa individual.

Para cada candidato, calcula-se A = exp(-0,5 * mean(((d - t)/s)^2))
sobre profundidade q05, área relativa e excentricidade; s é o
intervalo interquartil dos descritores médios por exame elegível
(com mínimo de 0,03). O escore de seleção é 0,8 * similaridade original
+ 0,2 * A. Esses pesos, temperatura, número de vizinhos e piso de escala
são escolhas operacionais fixadas para o ensaio exploratório, não
hiperparâmetros validados. A seleção mantém um doador por exame.
Após escolher os três, o registro afim/deformável, as reflexões,
o cálculo do suporte e os pesos de projeção continuam os do método
original; somente a seleção muda. Os canais geométricos originais
são preservados. A seleção genérica é conferida contra o registro
de doadores arquivado antes de comparar as alternativas.

A comparação inclui a qualidade dos atlas isolados e a inferência
no G3b-F8 congelado, nas sementes 42, 123 e 2026. A avaliação
verifica as máscaras e pesos do controle com o protocolo existente.
Dice/IoU por estrutura, médias, diferenças pareadas e IC95%
bootstrap de 10.000 reamostragens por exame após média das sementes.
Registra também quantos doadores e pixels mudaram e os descritores
das segmentações previstas. Nas predições, a cápsula é automática;
nas referências, manual, portanto esses descritores também refletem
diferenças de cápsula. Máscaras sem as três estruturas têm
descritores ausentes, não zeros artificiais. A classe 0 da predição
é tratada como desconhecida para os limites digitais. Não representa
a mesma incerteza que a lacuna da anotação humana.

Não há novo treinamento, novos pesos ou cache de atlas duplicado
em disco. A integração dos descritores à memória cooperativa (G6g)
depende dos resultados; não é implementada nesta etapa. Melhor MAE
não garante melhor segmentação. Comparar também G6f2_continuous
contra G6f2_mean para verificar se há benefício individual além da
preferência média, e contra G3b. Análises secundárias exploratórias.

## Execução

Na raiz do projeto:

    git pull --ff-only origin main
    .venv\Scripts\python.exe -m pytest tests/test_continuous_guide.py -v

Auditoria de descritores e qualidade dos atlas, sem inferência CUDA:

    .venv\Scripts\python.exe -m src.segmentation.experiments.g6f_continuous --audit-only

Avaliação completa:

    .venv\Scripts\python.exe -m src.segmentation.experiments.g6f_continuous --all-seeds

Sem argumentos: semente 42. A auditoria exige as dependências do
projeto e o cache Multi-Atlas original em results/family_g_03.
A etapa completa refaz a auditoria em memória, verifica seu selo e
executa as três sementes. Em caso de interrupção antes da conclusão,
preserve/renomeie a pasta *.building antes de repetir. Execuções
concluídas verificam os hashes e não sobrescrevem o resultado.
Não apagar os artefatos originais do G3b.

## Saídas locais

results/family_g_09/anatomy/:

- descriptor_summary.csv e reader_agreement.csv: G6f.1.
- queries.csv, neighbors.csv, donors.csv: rastreabilidade.
- atlas_summary.csv, atlas_contrasts.csv, atlas_metrics.csv,
  atlas_descriptors.csv: comparação isolada dos atlas.
- protocol.json e complete.json: protocolo e hashes.

results/family_g_09/s42/, s123/, s2026/:
métricas, descritores, changes.csv, máscaras novas e protocolos.

results/family_g_09/report_42_123_2026/:
summary.csv, contrasts.csv, descriptors.csv, changes.csv, protocol.json.

Para a próxima análise, enviar descriptor_summary.csv,
reader_agreement.csv, atlas_summary.csv, atlas_contrasts.csv,
summary.csv e contrasts.csv do relatório, além dos protocolos.

## Verificação e limites

Seis testes sintéticos de CPU passaram, incluindo reflexão,
geometria, lacunas desconhecidas, fallback A1, exclusão por exame
e fold, balanceamento por exame, estimação e seleção com orçamento
fixo. O runner foi compilado sintaticamente. A execução integrada
com exames, pesos e atlas reais ainda depende do ambiente local.
As escolhas são exploratórias e a validação já orientou etapas
anteriores. O script não lê pixels do teste, mas houve exposição
qualitativa a uma imagem identificada como pertencente a um conjunto
de teste de cápsula durante a discussão anterior; o G7 permanece
intacto, e uma nova coorte independente é necessária para uma
avaliação plenamente independente das variantes desenvolvidas.
