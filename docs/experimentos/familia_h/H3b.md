# H3b — Mapeamento cortical e disponibilidade regional

## Objetivo

H3a demonstrou que os descritores regionais são sensíveis
à qualidade das máscaras. H3b separa a disponibilidade de uma
medida (verificável na própria máscara) da exatidão anatômica
(que necessita de uma referência). Não usa limiares de fibrose.

Usa as máscaras G3b e os três G6g já arquivadas, três sementes,
A1 nas 50 imagens e A2 nos 49 pares. Valida a procedência do
H3a selado e dos arquivos H1a/H1b. As mesmas três regiões
geométricas do eixo PCA da cápsula prevista são compartilhadas
por todos os modelos e leitores em cada imagem; não são polos
anatômicos confirmados.

## Medidas intrínsecas

quality.csv contém área da cápsula, áreas dos tecidos,
fração cortical, fração sem classificação intracapsular,
componentes conexos do córtex e fração do maior componente,
área por terço e quantidade de terços com >=32 pixels.
Para leitores, a área capsular é a da própria anotação.
Os indicadores de disponibilidade são: córtex insuficiente,
geometria indisponível, regiões parciais ou regiões disponíveis.
São estados operacionais de suporte, nunca confiança clínica
nem garantia de segmentação correta. Imagem com máscara
incorreta pode ter três regiões disponíveis.

## Comparação com leitores

No rim inteiro (sector=0) e em cada terço (sector=1..3),
particiona os pixels em interseção cortical, omissões
intracapsulares, omissões extracapsulares, acréscimos em
região manual desconhecida, acréscimos em outro tecido anotado
e acréscimos fora da cápsula manual. Precisão conhecida exclui
os acréscimos desconhecidos do denominador; Dice convencional
usa a máscara anotada e deve ser interpretado com essa ressalva.
Não trata automaticamente uma região desconhecida como tecido
negativo. Regiões geometricamente indisponíveis ficam ausentes,
não recebem métricas zero. Relata recall, Dice, precisão
conhecida e frações de omissão/acréscimo, por leitor, em
casos comuns e com peso igual por exame. Bootstrap 10.000
reamostragens; diferenças exploratórias sem correção múltipla.

## Galeria local

Uma prancha de oito painéis por caso, G6g_individual seed42:
original, máscara automática com cápsula, A1, A2, mapa de
comparação A1, mapa de comparação A2, terços geométricos
e intensidade cortical com escala fixa 0–255. Ausência de A2
é indicada explicitamente. As pranchas são recortadas pela
união das cápsulas para inspeção na validação; esse recorte
serve apenas à exibição e não altera pixels das medidas.
O mapa é intensidade, não probabilidade de doença.
Imagens permanecem locais; revisar anonimização e autorização
antes de compartilhar qualquer prancha. Todos os 50 casos
em ordem do nome, sem selecionar apenas acertos.

## Execução

    .venv\Scripts\python.exe -m src.segmentation.experiments.cortical_quality_audit --stage quality
    Start-Process .\results\family_h_06\preview.png

Saída results/family_h_06/: quality.csv, regional_overlap.csv,
overlap_summary.csv, overlap_contrasts.csv, gallery.csv,
gallery/case_001.png a case_050.png, preview.png, protocol.json,
complete.json. Enviar os agregados e manifestos; a prancha é
opcional se autorizada. CPU, sem novo treino. Núcleo e
visualização testados sinteticamente; execução real pendente.
