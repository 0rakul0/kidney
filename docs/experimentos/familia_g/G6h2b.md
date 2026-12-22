# G6h.2b — Recuperação seletiva da classe zero intracapsular

## Evidência e desenho

G6h.2a confirmou os seis runs G6h.1: época zero selecionada,
nenhum ganho de IoU cortical nas 24 épocas treinadas, nenhuma
alteração nas 300 máscaras finais. As perdas de treino diminuíram;
não concluir ausência de aprendizado, mas ausência de ganho de
validação sob aquele protocolo. Relaxar a salvaguarda não resolveria
o problema observado. Mantém-se G6g_individual como referência.

G6h.2b é um diagnóstico de potencial de recuperação, sem treinamento.
Compara três regras predefinidas (margens de logits 0,25; 0,50; 1,00),
todas relativas aos mesmos logits nativos float32 arquivados em
family_g_11/logits_s{seed}. Não interpreta logits como probabilidades
calibradas. Para cada pixel candidato exige:

1. dentro da cápsula prevista;
2. classe prevista zero;
3. distância euclidiana ao córtex original <=
   clip(round(0,08*sqrt(area_da_capsula/pi)),1,16) pixels;
4. logit cortical >= logits medular e CEC;
5. logit de fundo menos logit cortical <= margem.

Não propaga recursivamente a expansão. Sem córtex inicial, não
acrescenta pixels. Não usa intensidade, anotação manual ou limiar
clínico para seleção dos candidatos. Só altera classe 0 para 1;
medula, CEC e pixels já corticais são preservados exatamente.
Não recupera córtex extracapsular. Margens e raio são escolhas
exploratórias, não parâmetros validados clinicamente.

## Avaliação

50 imagens A1/40 exames, 49 pares A1-A2/39 exames,
três sementes (42,123,2026). Compara IoU e Dice por estrutura,
recall global/mais claro/demais pixels, quantidade acrescentada,
e origem dos acréscimos em relação a cada leitor: córtex anotado,
outro tecido anotado, região manual desconhecida intracapsular,
exterior manual. Precisão conhecida = córtex acrescentado dividido
pelos acréscimos com referência conhecida; exclui desconhecidos
e registra sua fração separadamente. Não declara desconhecidos
verdadeiros positivos. Precisão e fração desconhecida têm cobertura
própria, exigindo valores das três sementes.

O oráculo apenas contabiliza a fração de córtex manual que estava
na classe zero dentro da cápsula; é limite superior do potencial
desse tipo de edição, nunca um estimador nem seleção de pixels.
A auditoria quantitativa usa MAE da média, P90, desvio padrão,
área, entropia e contraste GLCM do H1, sem erosão, com comparação
humana descritiva e casos completos comuns. Média por semente e
exame, bootstrap 10.000 exames; sem correção de multiplicidade.
Não promover automaticamente a melhor margem nesta validação.
Nova avaliação independente será necessária.

## Execução e integridade

    git pull --ff-only origin main
    .venv\Scripts\python.exe -m src.segmentation.experiments.cortical_next_audit --stage recovery

CPU, sem reexecutar rede ou alterar checkpoints. Requer arquivos
originais H1a/H1b, G3b/G6g, G6h1, diagnóstico G6h2a e os três
caches de logits em family_g_11. Confere hashes, máscaras e
proveniência dos caches nos runs selados de G6h1. A ordem dos
índices corresponde ao folds.csv original. Verifica argmax dos
logits dentro da cápsula (tol. 1e-6 para empate numérico).
Se faltar cache, preservar resultados; H2b e H3a podem rodar
separadamente.

Saída results/family_g_12/: geometry_summary.csv,
geometry_contrasts.csv, addition_summary.csv, additions.csv,
spatial_summary.csv, spatial_contrasts.csv, matched_summary.csv,
contrasts.csv, bias_summary.csv, bias_contrasts.csv, errors.csv,
metrics.csv, protocol.json e complete.json. Enviar agregados e
protocolos; preservar arquivos individuais para auditoria.

Núcleo e runner compilados; testes sintéticos verificaram restrição
0->1, preservação de outros tecidos, ausência de expansão sem
córtex, verificação de logits e partição de acréscimos. Execução
integrada com dados reais ainda pendente. Resultado negativo deve
ser preservado; recuperação da cápsula e novo treinamento seguem
condicionados à auditoria, não constituem esta implementação.

## Resultado real — desenvolvimento

Na ponderação por exame, IoU cortical soft_49 foi 43,531%
no G6g_individual e 43,533%, 43,525%, 43,488% nas margens
0,25, 0,50, 1,00. Não há ganho conclusivo nos contrastes.
A recuperação dos pixels acima do P90 aumentou, mas
a precisão conhecida dos acréscimos na margem 1,00 foi
44,72% (A1) e 63,71% (A2). Não promover o refinamento.
Ver [G6h.3a](G6h3a.md) para investigar o domínio capsular.
