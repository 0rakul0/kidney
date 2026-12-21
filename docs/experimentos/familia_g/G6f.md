# G6f — guia anatômico condicionado à configuração espacial do corte

## Hipótese

A ultrassonografia 2D representa um corte de uma estrutura 3D. No plano
transversal hilar o rim pode apresentar contorno em C; cortes próximos
aos polos podem parecer circulares. O córtex também se estende entre as
pirâmides medulares (colunas de Bertin). A geometria isolada não
identifica inequivocamente o plano de aquisição, o hilo ou a posição
tridimensional. Rins transplantados e variações anatômicas podem
apresentar distribuições diferentes.

Referências de fundamentação:

- Hansen, K. L.; Nielsen, M. B.; Ewertsen, C. Ultrasonography of the
  Kidney: A Pictorial Review. Diagnostics, 6(1), 2, 2016.
  https://doi.org/10.3390/diagnostics6010002
- Koratala, A.; Bhattacharya, D.; Kazory, A. Point of care renal
  ultrasonography for the busy nephrologist: A pictorial review.
  World Journal of Nephrology, 8(3), 44–58, 2019.
  https://doi.org/10.5527/wjn.v8.i3.44
- Sanroma, G.; Wu, G.; Gao, Y.; Shen, D. Learning-Based Atlas Selection
  for Multiple-Atlas Segmentation. CVPR, 2014.
  https://openaccess.thecvf.com/content_cvpr_2014/html/Sanroma_Learning-Based_Atlas_Selection_2014_CVPR_paper.html

A proposta é medir e explorar a diversidade da organização espacial
observada nas máscaras 2D, sem impor anéis concêntricos nem reconstruir
uma anatomia 3D. As categorias abaixo são descritores operacionais de
proximidade do CEC à periferia, não classes clínicas de vista longitudinal,
transversal ou oblíqua.

## 1. Auditoria das anotações

Para cada leitor disponível, mede-se a distância dos pixels do CEC
até a borda da cápsula manual, dividida pelo raio equivalente
sqrt(area/pi). O percentil 5 dessa distância, q05, define:

- contained: q05 >= 0,12 (CEC mais contido);
- peripheral: q05 <= 0,06 (CEC próximo à periferia);
- ambiguous: valores intermediários, referência incompleta, cápsula
  recortada pela borda da imagem, menos de 16 pixels de CEC,
  menos de 70% de rótulos conhecidos na faixa periférica ou desacordo
  entre os leitores disponíveis.

A faixa periférica corresponde a 0,08 do raio equivalente (mínimo
de um pixel de largura). Todos esses limites são escolhas operacionais
exploratórias, não valores clínicos validados. Referência A2 incompleta
não recebe voto negativo; utiliza-se A1 como no protocolo anterior.

Além da proximidade, calcula-se a cobertura cortical entre os pixels
conhecidos da faixa e a fração do CEC efetivamente encerrada pela máscara
cortical digital. Esta última usa o complemento do córtex com
conectividade 4 e identifica regiões não conectadas ao exterior
(conectividade 8 do córtex), sem fechamento morfológico. Um CEC
interno pode não estar envolvido pelo córtex. Lacunas de anotação,
cortes incompletos e resolução podem afetar a medida; não equivale à
continuidade anatômica verdadeira. O encerramento é um descritor
separado, não uma restrição ou critério de seleção dos bancos.

## 2. Inferência do contexto e atlas

Os doadores continuam sendo exclusivamente os do conjunto de treino
existente, com os mesmos registros, anotações e cápsulas OOF
verificados pelo protocolo do G3b-F8. As categorias dos doadores são
calculadas nas anotações nativas. Para uma consulta, usa-se somente
a imagem e a cápsula prevista; nenhuma anotação da consulta participa
da estimação de pesos ou seleção de doadores.

A similaridade de forma, textura normalizada e alongamento é a mesma
do Multi-Atlas existente, avaliada nas quatro reflexões. Seleciona
até 12 vizinhos de exames diferentes e agrega seus grupos com
softmax das similaridades (temperatura 0,06). Menos de 5 vizinhos
aciona a abstenção. Esses pesos de mistura não são probabilidades
calibradas do plano real do transdutor. O controle de classificação
usa a prevalência por exame dos doadores elegíveis.

Para as 234 imagens de treino, a auditoria exclui o exame e todo
o fold da consulta; para as 50 imagens de validação, somente os
doadores de treino são elegíveis. O protocolo é condicionado às
cápsulas OOF já existentes; não representa cross-fitting aninhado
de toda a cadeia de treinamento upstream.

Na validação, projeta-se um atlas específico de cada grupo não
ambíguo (k=3), desde que existam ao menos oito exames elegíveis no
grupo e três doadores disponíveis. Os bancos são disjuntos por exame
entre si e em relação aos doadores do atlas genérico k=3. Prioriza-se
o grupo com menos exames na alocação. A massa de um grupo indisponível
ou ambíguo retorna ao atlas genérico. A mistura é realizada sobre
massa conjunta de tecido e suporte, e só então normalizada.
Os canais geométricos existentes são preservados.

## 3. Experimentos controlados

| Variante | Guia |
| --- | --- |
| G3b | Multi-Atlas original k=3 |
| G6f_k9 | Multi-Atlas genérico k=9 |
| G6f_uniform | Mesmos campos da mistura adaptativa, pesos uniformes |
| G6f | Mistura condicionada às configurações espaciais estimadas |

O controle k=9 limita a confusão por maior orçamento de doadores
(mistura usa no máximo nove exames, pode usar menos em caso de
abstenção). O controle uniforme isola o efeito dos pesos adaptativos
para os mesmos campos. Primeiro comparam-se os guias isolados;
depois substitui-se apenas o guia no G3b-F8 congelado. Os nove
modelos intrarrenais do G7 não são alterados. Não há novos pesos,
treinamento ou novos checkpoints neste experimento.

Avaliar Brier multiclasses e matriz de confusão dos grupos,
concordância dos leitores e tamanhos das coortes; Dice e IoU contra
A1, A2 e votos suaves dos pares completos; diferenças pareadas
com 10.000 reamostragens por exame após média das sementes; e
descritores das máscaras previstas contra cada leitor. As análises
por grupo são exploratórias e podem ter amostras pequenas.
Um ganho em IoU não demonstra, sozinho, melhor topologia.

Se a informação espacial for útil, a próxima fase proposta (G6g)
é testar esses campos e pesos como contexto explícito da memória
cooperativa e dos especialistas do AC-MoE. Ainda não se introduz
uma restrição de fechamento cortical nem se treina esse adaptador
neste commit. Nenhuma alteração dos experimentos G6c–G6e.

## 4. Execução

Na raiz do projeto, em PowerShell:

    git pull --ff-only origin main
    .venv\Scripts\python.exe -m pytest tests/test_topology_guide.py -v

Primeiro, auditoria e qualidade dos atlas sem inferência CUDA:

    .venv\Scripts\python.exe -m src.segmentation.experiments.g6f_topology --audit-only

Depois, a avaliação nas três sementes com o G3b-F8 já treinado:

    .venv\Scripts\python.exe -m src.segmentation.experiments.g6f_topology --all-seeds

Sem argumentos avalia a semente 42. A etapa de auditoria precisa das
dependências do projeto e do cache verificado do atlas original,
mas não executa o modelo CUDA. Campos são calculados em memória
novamente quando necessário, para evitar duplicar o cache em disco.
Execuções concluídas verificam hashes e não sobrescrevem seus
resultados. Em caso de interrupção preserve/renomeie a pasta
*.building antes de repetir. Não remover os artefatos originais.

Saídas locais em results/family_g_08/:

- topology/queries.csv: grupos observados por leitor, proximidade,
  cobertura, encerramento, pesos inferidos e disponibilidade dos bancos.
- topology/classification.csv, confusion.csv, cohorts.csv: auditoria.
- topology/neighbors.csv e donors.csv: rastreabilidade.
- topology/atlas_summary.csv, atlas_contrasts.csv, atlas_by_group.csv,
  atlas_metrics.csv e atlas_topology.csv: qualidade dos guias.
- s42/, s123/, s2026/: métricas, máscaras novas e protocolos.
- report_42_123_2026/: summary.csv, contrasts.csv, by_group.csv,
  topology_metrics.csv e protocol.json.

## 5. Limites de validação e preservação do teste

Sete testes sintéticos em CPU passaram: proximidade, encerramento
digital distinto de proximidade, ambiguidade, invariância à reflexão,
exclusão por exame/fold, balanceamento por exame e mistura/fallback.
O runner foi compilado sintaticamente; ainda não foi executado
com os dados reais, modelos e cache no ambiente local.

O script não lê pixels ou máscaras do conjunto de teste. Entretanto,
uma imagem identificada pelo nome como pertencente a um conjunto de
teste de cápsula foi exibida durante a discussão da hipótese. Tratar
isso como exposição qualitativa, verificar a correspondência de
exame com o manifesto local e não alegar cegamento completo.
O G7 publicado permanece intacto. Para avaliação plenamente
independente das novas variantes, reservar uma nova coorte
independente antes de qualquer escolha a partir de resultados de teste.
Os limiares acima e a seleção de arquiteturas permanecem exploratórios;
não escolher valores usando imagens/labels de teste.
