# Roadmap e limitações

[← Wiki](README.md)

## Objetivo desta página

Esta página separa claramente:

- o que o projeto já demonstrou;
- o que ainda é limitado;
- o que precisa ser validado;
- quais são os próximos passos técnicos e científicos.

## O que já está estabelecido

O projeto já possui:

- pipeline de segmentação renal;
- comparação entre arquiteturas;
- segmentação intrarrenal;
- consenso entre modelos;
- expansão por pseudo-rótulos;
- Curadoria Web;
- edição de máscaras;
- rastreabilidade por revisor;
- inferência local;
- protocolo exploratório de ecogenicidade.

## Limitação 1 — propagação de erro

A arquitetura é em cascata.

Logo:

```text
erro na cápsula
→ erro na ROI
→ erro intrarrenal
→ erro na ecogenicidade
```

A qualidade da primeira etapa continua sendo crítica.

## Limitação 2 — pseudo-rótulos

Uma pseudo-máscara pode parecer plausível e ainda estar anatomicamente incorreta.

Por isso, pseudo-rótulos são úteis para:

- expansão;
- triagem;
- experimentos;
- preparação de fila.

Mas não devem ser confundidos com referência clínica revisada.

## Limitação 3 — segmentação intrarrenal

Córtex e medula são estruturas de limite menos definido que a cápsula.

Isso explica parte da diferença entre o Dice da cápsula e o Dice intrarrenal.

## Limitação 4 — ecogenicidade

A intensidade do ultrassom não depende apenas do tecido.

Pode variar com:

- ganho;
- TGC;
- profundidade;
- equipamento;
- preset;
- compressão;
- pós-processamento.

Portanto, as medidas atuais devem ser interpretadas como relativas e exploratórias.

## Limitação 5 — ausência de desfecho clínico

O pipeline atual não possui, de forma consolidada, referência clínica/histológica suficiente para afirmar associação causal com fibrose ou DRC.

Esse é um limite científico, não apenas técnico.

## Limitação 6 — generalização externa

Boa performance no kidneyUS não garante desempenho idêntico em:

- outro hospital;
- outro equipamento;
- outro operador;
- outra população.

A expansão MONAI ajuda na diversidade, mas não substitui validação externa controlada.

## Prioridade 1 — concluir base curada

Criar um conjunto em que cada máscara utilizada como referência final possua:

- origem;
- revisor;
- expertise;
- status;
- versão;
- data.

## Prioridade 2 — medir concordância

Um lote revisado independentemente pode permitir medir:

- concordância aceitar/corrigir/rejeitar;
- Dice entre revisores;
- IoU entre revisores;
- diferença entre especialista e não especialista treinado.

## Prioridade 3 — congelar avaliação final

Após a curadoria, criar um teste final:

- independente;
- por paciente/exame;
- não reutilizado para seleção de modelo;
- totalmente revisado.

## Prioridade 4 — comparar três cenários

Uma comparação cientificamente interessante é:

| Cenário | Pergunta |
|---|---|
| Manual inicial | Qual é o baseline? |
| Pseudo-rótulos automáticos | Quanto a automação ajuda? |
| Human-in-the-loop | Quanto a revisão melhora a expansão? |

## Prioridade 5 — validar ecogenicidade

O protocolo córtex–CEC deve passar por análise de sensibilidade.

Exemplos:

- raio da ROI;
- número de pares;
- profundidade;
- erosão;
- escolha automática versus manual;
- estabilidade entre revisores.

## Prioridade 6 — incorporar dados clínicos

Uma fase clínica futura pode incluir:

- eGFR;
- creatinina;
- laudo;
- diagnóstico;
- histopatologia, quando disponível.

Essa etapa exige governança e desenho de estudo próprios.

## Prioridade 7 — coorte externa

Uma possível fase HUPE pode funcionar como avaliação externa.

Idealmente, deve ser tratada como coorte separada.

## Evolução da Curadoria Web

Para uso local, SQLite é suficiente.

Para uso institucional multiusuário, considerar:

- autenticação;
- autorização;
- PostgreSQL;
- controle de concorrência;
- armazenamento central;
- trilha de auditoria;
- backups;
- versionamento das regras de revisão.

## Evolução do pipeline

Possíveis extensões técnicas:

- active learning;
- seleção de casos por incerteza;
- ensemble;
- calibração probabilística;
- análise de qualidade automática;
- modelos com atenção;
- segmentação hierárquica;
- aprendizado semi-supervisionado.

Essas extensões só devem ser priorizadas depois de estabilizar o protocolo de referência.

## Critério de resultado publicável

Um resultado forte deve ter:

1. pergunta científica definida;
2. população definida;
3. dataset identificado;
4. split reproduzível;
5. rótulo confiável;
6. baseline;
7. comparação justa;
8. métrica apropriada;
9. análise de erro;
10. limitações;
11. checkpoint;
12. commit;
13. protocolo de curadoria.

## Objetivo de longo prazo

O objetivo do projeto não é apenas produzir uma máscara.

A meta é construir uma infraestrutura capaz de conectar:

```text
imagem
→ anatomia
→ curadoria
→ medida quantitativa
→ hipótese clínica
```

mantendo rastreabilidade entre todas essas etapas.

## Próximo marco recomendado

O marco científico mais importante é concluir um conjunto curado e congelado que permita comparar, no mesmo protocolo:

- modelo manual;
- pseudo-rotulagem;
- human-in-the-loop.

Esse conjunto pode se tornar a base metodológica central da dissertação e de uma publicação posterior.

## Prioridades atualizadas — 22/12/2026

A finalidade científica é avaliar quantitativamente o córtex renal no
ultrassom observado. A forma 3D estimada não é requisito nem fonte de
ecogenicidade não observada. R1–R4c foram executados em condições
experimentais; R4d está suspenso e R5a é apenas visualização opcional.

| Marco | Situação / critério |
|---|---|
| Curadoria Web | preservar versões, leitor e proveniência |
| G6g | implementado; receber resultados dos controles e ablações |
| G6h | futuro, foco cortical e propagação de erro de medidas |
| G7 | protocolo congelado anterior; não selecionar nova arquitetura pelo teste |
| H1a | implementado, medir viés e cobertura em máscaras arquivadas |
| H2 | comparação relativa, profundidade/ganho/TGC, referência qualificada |
| H3 | mapa espacial 2D, análise de heterogeneidade |
| Validação clínica | futura, coorte e desfechos apropriados |
| R5a | extra, envoltória estimada e evidência no corte observado |

A validação de desenvolvimento já foi reutilizada; uma nova coorte
independente é necessária para sustentar generalização do AC-MoE.
Ver [consolidação e referências](contribuicoes-e-referencias.md) e
[H1a](../experimentos/familia_h/H1a.md).

## Marco seguinte — H1b (22/12/2026)

G6g e H1a concluídos em desenvolvimento. H1b implementado:
comparar os três braços G6g com G3b nos mesmos casos/leitores
e medir omissões relativas à intensidade cortical e à cápsula.
G6h será decidido após esse diagnóstico. Não requer nova rede,
não usa teste nem visualização 3D. Ver [protocolo H1b](../experimentos/familia_h/H1b.md).

## G6h.1 e H1c

H1b concluído em desenvolvimento: ganhos quantitativos pequenos,
omissões desproporcionais de pixels mais claros e perda de
heterogeneidade. G6h.1 implementado, compara supervisão cortical
legada e mascarada com a mesma cabeça residual e G6g congelado.
H1c integrado mede Dice/IoU e atributos com casos pareados.
Aguardando auditoria de spatial.csv e treinamento real.
G6h.2/refinamento adicional e cápsula ficam condicionados a resultados.
Ver [G6h.1](../experimentos/familia_g/G6h1.md).

## G6h.2a e H2a — frentes paralelas

G6h.1/H1c concluído sem benefício nas métricas finais. G6g_individual
continua a referência cooperativa. [G6h.2a](../experimentos/familia_g/G6h2a.md)
implementado para auditar as épocas, a salvaguarda e as máscaras finais;
G6h.2b e G6h.3 condicionados ao diagnóstico. Em paralelo,
[H2a](../experimentos/familia_h/H2a.md) implementado: relações de
intensidade córtex/CEC e córtex/medula, globais e com suporte vertical
pareado. Aguardando execução real dos dois novos scripts. H3 e
validação independente continuam pendentes. 3D permanece opcional.

## G6h.2b, H2b e H3a — avanço sem novo treinamento

G6h.2a concluído: seis seleções de época zero, 0/24 épocas
treinadas com ganho e 300 máscaras finais idênticas. H2a
concluído, com cobertura limitada para córtex/CEC pareado.
[G6h.2b](../experimentos/familia_g/G6h2b.md) investiga recuperação
seletiva 0->1; [H2b](../experimentos/familia_h/H2b.md) amplia o
suporte vertical com tolerâncias limitadas; [H3a](../experimentos/familia_h/H3a.md)
mede intensidade regional no plano observado. Os três ensaios
estão implementados; execução real pendente. Sem promoção de
checkpoints. A recuperação extracapsular permanece pendente.
Executar os três com o módulo cortical_next_audit sem argumentos
ou separadamente com --stage recovery/h2b/h3.

## G6h.3a, H3b e H4a — próximo marco

G6h.2b, H2b e H3a concluídos em desenvolvimento. G6h.2b
não foi promovido; G6g_individual segue referência.
H2b mostrou cobertura limitada córtex/CEC e benefício
exploratório de near_05 para córtex/medula. H3a mostrou
reduções exploratórias de erro do P90 nos terços 1 e 3.

Implementados: [G6h.3a](../experimentos/familia_g/G6h3a.md)
(auditoria da cobertura capsular), [H3b](../experimentos/familia_h/H3b.md)
(disponibilidade regional e galeria comparativa) e
[H4a](../experimentos/familia_h/H4a.md) (perfil integrado).
Executar cortical_quality_audit sem argumentos ou separar
--stage capsule, quality, profile. H3b/H4a CPU; replay da
cápsula CUDA. H4a depende de H3b. A classificação intrarrenal
com cápsula expandida (G6h.3b) depende dos resultados de G6h.3a.
Validação independente, calibração e associação clínica
continuam pendentes. 3D é complementar, não requisito.
