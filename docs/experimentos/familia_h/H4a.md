# H4a — Consolidação do perfil quantitativo cortical

## Atualização de rastreabilidade (23/12/2026)

Para novas rodadas, utilizar [H4a.1](H4a1.md), com saída em
`results/family_h_08`. O produtor e os arquivos H4a em `family_h_07`
permanecem preservados. No H4a, os nove descritores relativos eram
calculados corretamente a partir de H2b com erosão de um pixel, mas seus
erros, resumos e contrastes eram identificados como `erosion=0`.
H4a.1 corrige esse metadado para `erosion=1`, explicita a unidade do erro
e revalida os indicadores escalares H3b com as cápsulas manuais atuais.
Essa correção não demonstra melhoria de desempenho ou validação clínica.

## Objetivo

Reunir atributos corticais em uma unidade de observação
explícita, sem criar um classificador de fibrose na ausência
de referência clínica. O perfil integra H1b (global), H2b
(ecogenicidade relativa), H3a (regional) e H3b (disponibilidade).
A segmentação cooperativa permanece a referência G6g; nenhum
refinamento é promovido pelo perfil.

## Estrutura

Uma linha por imagem, exame, modelo e semente. A1 e A2
permanecem referências separadas, seed=0. Os quatro modelos
automáticos têm seeds 42, 123, 2026. Esperam-se 699 linhas:
50 * 4 * 3 = 600 automáticas e 99 manuais. Não interpretar
linhas de sementes ou imagens do mesmo exame como pacientes
independentes. Verifica chaves exatas, duplicatas, área cortical
e selos dos resultados. Não agrega máscaras de sementes.

41 descritores esperados:
- 11 globais H1b: área, média, mediana, desvio padrão, IQR,
  P10, P90, entropia e três atributos GLCM;
- 9 relativos H2b: razão, diferença e contraste para córtex/CEC
  global, córtex/medula global e córtex/medula near_05;
- 21 regionais H3a: sete atributos em cada um dos três terços
  geométricos (área, fração, média, P90, desvio padrão, entropia,
  contraste GLCM).

H1b e H3a utilizam ROI sem erosão; H2b utiliza erosão de um
pixel. Medidas relativas mantêm status, suporte e deslocamento
quando disponíveis. O suporte por linhas registrado para o
método global é apenas um diagnóstico, não o peso da média
global. A escolha CEC global e medula near_05 decorre dos
resultados exploratórios H2b; não é seleção validada em teste.
As duas medidas de medula são complementares. Os demais
métodos do H2b permanecem arquivados.

As intensidades são níveis de cinza originais de 8 bits e
não medidas físicas calibradas de ecogenicidade. Áreas em
pixels, não mm². Ganho, TGC, profundidade acústica, compressão
e aquisição podem influenciar os valores. Não inventa medidas
de órgãos externos. Não imputa ausência de região ou descritor.
Não normaliza intensidades pela ROI.

Inclui disponibilidade, quantidade de regiões válidas,
frações capsulares e quantidade de atributos disponíveis.
A quantidade de atributos disponíveis não constitui escore
de saúde, gravidade ou qualidade diagnóstica. As referências
humanas são usadas apenas para auditoria de erro, nunca
como atributos da linha automática. Não mistura rótulos
de referência com dados de inferência.

## Avaliação

MAE, viés e contrastes pareados por descritor, nas mesmas
imagens válidas para quatro modelos, três sementes e dois
leitores. A2-A1 é comparação descritiva. Peso igual por exame,
bootstrap 10.000 reamostragens. Cobertura de atributos por
modelo e semente também registrada. Não declara equivalência
humana, causalidade ou diagnóstico. Nenhum score composto
de doença e nenhum ajuste de hiperparâmetro clínico.

## Execução

    .venv\Scripts\python.exe -m src.segmentation.experiments.cortical_quality_audit --stage profile

CPU. Requer H1b, H2b, H3a e H3b locais e selados. Saída
results/family_h_07/: profile.csv, feature_dictionary.csv,
matched_summary.csv, contrasts.csv, errors.csv, coverage.csv,
feature_coverage.csv, protocol.json e complete.json.
Preservar todos os arquivos originais; o script não altera
os resultados anteriores. Enviar agregados, dicionário e
manifestos. Perfil individual com identificadores anonimizados
somente quando necessário. Execução real pendente.

A futura associação com fibrose/IFTA exige referência clínica
adequada, controle de aquisição, coorte independente e desenho
estatístico próprio. Não criar rótulos de fibrose a partir de
intensidades ou de concordância entre modelos.
