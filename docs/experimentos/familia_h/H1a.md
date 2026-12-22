# H1a — auditoria quantitativa do córtex observado

A pergunta é: **a máscara automática preserva as medidas do tecido cortical?** Um Dice alto do rim inteiro não resolve essa questão. A etapa não classifica fibrose, não treina uma rede e não depende de reconstrução 3D.

## Protocolo

- Reutiliza G3b-F8 (k3 deformável, alpha 0,5) arquivado, nas sementes 42, 123 e 2026. Não promove G6g sem seus resultados.
- 50 imagens de validação, 40 exames; A1 em 50 e A2 em 49 pares completos. Não lê pixels de teste; confere partição, exames e SHA dos manifestos, imagens originais e anotações. Confere hashes dos checkpoints e três métricas A1 arquivadas por imagem. Não reexecuta a rede: igualdade das métricas não prova identidade pixel a pixel, por isso grava hashes das máscaras efetivamente medidas.
- Usa rótulo cortical 1 no tamanho nativo. Não recorta manualmente a referência pela cápsula prevista: o erro da cascata deve aparecer na medida. A referência incompleta não é tomada como tecido negativo conhecido. Não usa o brilho de pixels fora da ROI.
- Imagem original em cinza 8 bits, sem CLAHE, sem resize e sem normalização por ROI. Intensidade B-mode disponível (unidades digitais), não coeficiente acústico calibrado.
- ROI integral e erosão 3x3 (1 pixel), análises de sensibilidade fixas, sem escolher a melhor por resultado. Área em pixels; não inferir mm² ou espessura sem calibração.
- Área, média, mediana, desvio populacional, IQR, P10, P90; entropia de histograma em 32 bins fixos (largura 8), GLCM simétrica agregada dos deslocamentos (0,1), (1,0), (1,1), (1,-1). Ambos pixels devem estar na ROI. Contraste = soma p(i,j)(i-j)²; homogeneidade = soma p(i,j)/(1+(i-j)²); energia (segundo momento angular) = soma p². Não reivindica conformidade integral IBSI. Distância em pixels e diagonal sqrt(2), não distância física padronizada.
- Menos de 32 pixels ou de 32 pares válidos: respectivos descritores ausentes, nunca zero. Área ainda é registrada. Cobertura de casos/exames explicitada. Limiar operacional não clínico.
- Comparações G3b–A1, G3b–A2 e A2–A1 (49 pares). O erro médio e o absoluto são calculados por semente, depois por imagem e por exame com pesos iguais. Os IC exploratórios de MAE usam 2.000 reamostragens bootstrap por exame (seed 2026) apenas casos completos nas sementes. Não comparar MAE de grupos com coberturas distintas como se fossem a mesma amostra.
- H1a é desenvolvimento exploratório: não prova concordância clínica nem associação histológica; diferença entre leitores não é erro absoluto de uma verdade perfeita. Referências: Haralick1973, Zwanenburg2020IBSI, BlandAltman1986, Manley2001, Moghazi2005.

## Execução

    .venv\Scripts\python.exe -m pytest tests/test_cortical_features.py -q
    .venv\Scripts\python.exe -m src.segmentation.experiments.h1_cortical_audit

CPU, dependências já usadas na segmentação (numpy, scipy e imports existentes). Necessita os três arquivos de pesos e máscaras arquivados do G3b, manifestos native_capsule_04 e anotações originais. Saída results/family_h_01/: features.csv, errors.csv, summary.csv, sources.csv e protocol.json. Repetir regenera relatórios, não modifica modelos, dados ou G7. Enviar summary.csv, protocol.json e errors.csv (revisar identificadores anonimizados antes de compartilhar); não enviar imagens ou pesos. Quatro testes unitários sintéticos passaram; runner compilado, execução integrada com dados reais pendente.

## R5a opcional

    .venv\Scripts\python.exe -m src.segmentation.experiments.h1_cortical_audit --preview
    Start-Process .\results\family_h_01\r5a_preview.html

Usa a primeira imagem de validação na ordem do nome (sem escolher pelo resultado), cápsula prevista, rótulos G3b seed42 e prior P50 do R4b. Requer shape_prior.json e dependências do R4a. Envoltória paramétrica, não SSM R4c: não conhecemos pose ou escala física no KidneyUS. Subamostra somente a exibição (maior dimensão <=192 pixels amostrados, passo documentado), mantendo valores originais amostrados no plano; H1 usa pixels nativos. Não propaga rótulos internos, brilho ou fibrose fora do plano. HTML local contém dados de imagem; não publicar. Preview opcional não validado com caso real. Nenhum ganho do R é necessário para concluir o estudo.

## Próximos passos

G6g: auditoria e avaliação dos três braços; G6h: só depois comparar refinamento cortical com baseline congelado e supervisão explícita para desconhecidos. Avaliar não só IoU/Dice, mas viés e disponibilidade de medidas. H2: comparação córtex/medula e protocolo córtex/CEC já existente, referências hepática/esplênica apenas quando visíveis e qualificadas, controle de profundidade e aquisição. H3: distribuição espacial no plano observado e robustez. G7: avaliação congelada do protocolo existente; para variantes novas, nova coorte independente, pois validação orientou escolhas e houve exposição qualitativa prévia a exemplo de teste da cápsula. Estudo clínico exige dados de função renal e/ou histologia, governança e validação próprios.

## Resultados de desenvolvimento recebidos (22/12/2026)

49 pares completos/39 exames, três sementes. Na comparação de
casos comuns sem erosão, MAE G3b médio dos dois leitores e A2-A1,
respectivamente: intensidade média 4,839 e 5,247; P90 6,765 e
6,474; desvio padrão 3,613 e 2,826. Viés médio G3b: área
-1392,862 pixels, intensidade média -1,600, P90 -3,671,
desvio -2,224. A auditoria H1a foi executada pelo pesquisador;
os erros enviados reproduzem esses agregados. Resultados
exploratórios, sem prova de equivalência ou diagnóstico.
Próximo passo: [H1b](H1b.md) com as máscaras G6g arquivadas
e análise espacial de omissões.
