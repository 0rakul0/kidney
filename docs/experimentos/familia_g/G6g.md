# G6g — Memória anatômica contínua cooperativa

## Motivação e hipótese

G6f.1 apresentou redução do MAE para a excentricidade do CEC e
sua profundidade média normalizada, tanto nas consultas de treino
excluindo o fold quanto na validação. Na validação, as reduções
relativas foram aproximadamente 18,14% e 25,58%, respectivamente.
G6f.2 não demonstrou ganho relevante de segmentação quando apenas
substituiu o atlas no roteador congelado. A hipótese G6g investiga
se os especialistas podem usar essas informações explicitamente
na memória anatômica compartilhada, sem alterar a seleção dos
atlas. Não é uma reconstrução 3D nem uma classificação do plano
do transdutor.

## Desenho controlado

Os quatro especialistas originais (córtex, medula, CEC e interfaces)
e o G3b-F8 (atlas k=3, deformável, alpha 0,5) permanecem congelados
em modo eval. A adaptação é G6d-like: cada especialista recebe
características visuais e espaciais, memória global e sua evidência
original, e consulta os outros especialistas por atenção local e
global. A memória recebe, adicionalmente, uma projeção aprendida
de quatro escalares: excentricidade, profundidade média e suas
duas dispersões. A projeção linear sem bias, GELU e segunda camada
sem bias produz um token de 32 componentes, somado à memória
global. A escala fixa de entrada 4 é uma escolha operacional.
Todos os braços têm a mesma arquitetura e quantidade de parâmetros:

- G6g_none: vetor zero; cooperação sem descritores adicionais.
- G6g_mean: média e desvio dos descritores médios por exame elegível.
- G6g_individual: média ponderada e desvio ponderado dos até 12
  vizinhos da consulta G6f.1. Na abstenção usa o vetor G6g_mean.

As dispersões não são probabilidades nem intervalos calibrados.
A comparação individual/mean avalia o efeito conjunto de valores
individualizados e sua dispersão; não separa os dois componentes.
O braço none é um novo controle treinado, não os pesos selecionados
do G6d anterior. A comparação com G3b mede o efeito combinado
do adaptador/cooperação; não isola exclusivamente a atenção entre
especialistas. G6c–G6e continuam disponíveis como ensaios separados.

O atlas espacial de sete canais e o roteamento original são iguais
em todos os braços. Os ajustes são residuais, limitados a +/-2 nos
logits, com saída inicial nula e máscara da cápsula prevista.
Não há regras obrigatórias de anel cortical, expansão extracapsular
ou refinamento iterativo nesta fase. A extensão G6h permanece futura.

## Proveniência e prevenção de vazamento

Reutiliza o cache Multi-Atlas verificado de family_g_03 e o resultado
selado de G6f.1 em family_g_09/anatomy. Verifica os hashes, código,
partição, anotações e manifestos. Reconstrói a média, escala,
dispersão e estimativa dos descritores usando apenas os doadores
e os escores de vizinhança arquivados; valida a exclusão do exame
e fold do treino, a exclusão de qualquer doador de validação,
pesos, contagens e igualdade numérica com a auditoria G6f.1.
Nenhuma coluna ref/a/b da consulta é usada no vetor de entrada.
Os escores de busca já selados são reutilizados, não recalculados.
As anotações da consulta de treino são utilizadas somente como
alvos supervisionados; não entram em seu contexto. As cápsulas e
predições do G3b provêm do protocolo anterior: não há refit aninhado
de toda a cadeia upstream, e os pesos intrarrenais congelados
viram as imagens de treino durante seu treinamento original.

## Treino e avaliação

234 imagens treino, 50 validação (49 pares completos), sementes
42, 123 e 2026, até 12 épocas, paciência 4 e delta 0,001, AdamW
lr 5e-4 e wd 0,01, batch 1, FP32, flip horizontal sincronizado.
Os descritores são invariantes ao flip. Mesma inicialização dos
adaptadores por semente e ordem de treino entre os braços.
Mantém a perda do ensaio G6d: Dice de votos suaves + 0,1 perda
auxiliar dos especialistas + 0,01 regularização L1 do residual.
Não muda a semântica de supervisão anterior para regiões não
anotadas. Treina somente adaptadores. A seleção usa IoU média
A1 na validação, incluindo época zero. Confere igualdade das
máscaras na época zero com o G3b arquivado. Isso preserva o
controle se nenhuma época melhorar a métrica de seleção, mas
não garante ganho contra A2, consenso, por classe ou em exames
novos.

Relatórios de Dice/IoU por classe para A1, A2 e votos suaves,
contrastes pareados (10.000 reamostragens por exame, média das
sementes antes do bootstrap). Contrastes prioritários exploratórios:
G6g_individual versus G6g_mean e G6g_none, em IoU média soft_49.
Ablation de inferência com os mesmos pesos selecionados de
G6g_individual, trocando somente seu vetor pelo G6g_mean
(G6g_individual_as_mean); não é um modelo adicional treinado,
nem é usado para selecionar pesos. Registra alterações de pixels
frente ao G3b e pesos de atenção local/global (não equivalem à
explicação causal). Índices 0, 1, 2 e 3 dos especialistas correspondem
a córtex, medula, CEC e interfaces.

## Execução

Na raiz do repositório:

    git pull --ff-only origin main
    .venv\Scripts\python.exe -m pytest tests/test_g6g.py -v
    .venv\Scripts\python.exe -m src.segmentation.experiments.g6g_train --audit-only

A auditoria requer o cache original e o diretório completo e
selado results/family_g_09/anatomy. Não executa a rede CUDA.
Para o primeiro ensaio (três braços, semente 42):

    .venv\Scripts\python.exe -m src.segmentation.experiments.g6g_train

Após conferir a execução, três sementes:

    .venv\Scripts\python.exe -m src.segmentation.experiments.g6g_train --all-seeds

A opção --variant G6g_individual (ou G6g_none/G6g_mean) limita
a execução a um braço. Repetir a linha retoma da última época
completa e verifica runs concluídos. Em caso de interrupção
na exportação, preservar/renomear a pasta *.building do run
afetado antes de retomar. Não modificar nem apagar os resultados
originais ou seus protocolos. Apenas adaptadores e estado de
otimização são salvos; sem duplicar pesos do backbone nem
persistir um novo cache de características de imagens.

## Saídas

results/family_g_10/context/: contexts.csv e protocolos selados.
results/family_g_10/{variant}_s{seed}/: best_adapter.pth, resume.pth,
summary.json, history.csv, protocol.json, complete.json e exports/
(máscaras nativas, metrics.csv, changes.csv, communication.csv e
counterfactual*.csv para o braço individual).

results/family_g_10/report_G6g_none_G6g_mean_G6g_individual_42_123_2026/:
summary.csv, contrasts.csv, metrics.csv e protocol.json.

## Verificação e limitações

Seis testes sintéticos passaram em CPU usando os módulos anteriores
com seus hashes Git conferidos: identidade inicial, gradientes,
influência do contexto após atualização, limites residuais,
capacidade igual, congelamento e remoção de hooks, recuperação
sem ler rótulos da consulta, rejeição de vazamento/alteração e
fallback. O script de treino foi compilado sintaticamente; o
treinamento integrado com os exames, pesos e CUDA locais ainda
não foi executado. O uso de hooks locais segue o módulo anterior
e não é adequado a chamadas concorrentes na mesma instância.
O experimento é exploratório e não acessa imagens de teste.
Houve exposição qualitativa prévia a uma imagem identificada
como teste de cápsula; o G7 permanece intacto. A validação já
orientou escolhas anteriores; reservar nova coorte independente
para avaliação final das variantes desenvolvidas.

## Resultados de desenvolvimento recebidos (22/12/2026)

Consenso suave, 49 imagens/39 exames, três sementes. IoU cortical
G3b/none/mean/individual: 42,532/43,183/43,209/43,295%.
IoU média: 55,189/55,592/55,663/55,694%. Individual vs G3b:
+0,504 p.p. na IoU média, IC95% [0,111; 0,975]; individual vs
mean: +0,031 [-0,013; 0,080]. Ganho da personalização ainda
incerto na métrica primária. Não promover modelo com base apenas
na sobreposição. Ver [H1b](../familia_h/H1b.md) para medir o efeito
sobre os descritores corticais antes do G6h. Não houve novo acesso
ao teste; avaliação externa continua necessária.
