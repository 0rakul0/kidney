# Roadmap científico e técnico — AC-MoE renal

Atualização: 01/01/2027. Documento central de acompanhamento; preservar experimentos anteriores e suas versões.

## Norte científico

Localizar o córtex renal pela organização anatômica, inclusive suas extensões entre pirâmides (colunas de Bertin), sem depender exclusivamente da ecogenicidade. Caracterizar intensidade e textura posteriormente, nas imagens originais. O estudo não diagnostica fibrose nem pressupõe que hiperecogenicidade seja específica de fibrose. Validar a seleção da ROI e a caracterização contra referências humanas; considerar ganho, profundidade, equipamento e limitações de escala física.

Decisão atual: KidneyUS como fonte de imagens; A1/A2 e seu consenso A3 apenas como comparadores históricos. A hipótese de que a medula legada inclua colunas de Bertin precisa de auditoria, não é fato universal demonstrado. Construir anotação própria, assistida por IA e revisada por humanos; não inicializar a anotação independente com máscaras ou pesos renais legados. Manter imagens e divisões por exame; reservar teste independente. Revisão de pesquisa não significa validação clínica.

## 1. Entregas e experimentos anteriores

Status: **implementado** significa código publicado; **executado** exige evidência de execução; **validado** exige avaliação apropriada. Não confundir os três estados.

| Frente | Estado | Observação |
|---|---|---|
| Benchmark UNet, UNet++, DeepLabV3, SegFormer | Histórico | Comparações iniciais de segmentação renal; preservar relatórios e protocolo |
| Segmentação em duas etapas, cápsula e estruturas intrarrenais | Implementada, histórico experimental | Limitação: isolamento rígido pode excluir córtex |
| AC-MoE G3b / Família G | Implementada, histórico experimental | Encoders multiescala, quatro especialistas, roteador, atlas e cooperação |
| G6b/G6f | Implementados, histórico experimental | Comparações e relações topológicas |
| G7 | Implementado, histórico experimental | Canais perceptivos, largura, cooperação e consenso A3 |
| G8a/b/c | Implementados, histórico experimental | Supervisão ponderada, peso cortical e descongelamento seletivo |
| G8-O/d/e | Implementados; arquivos de resultados enviados anteriormente | Oracle de cápsula manual, atlas de consenso e resolução espacial; números e comparações devem ser revalidados nos CSVs antes da dissertação |
| G9a/b | Implementados | Diagnósticos de dilatação da ROI e complementaridade; resultados não consolidados neste roadmap |
| G10 inicial | Implementado | Auditoria do possível viés medular e supervisão parcial; não é o novo treinador |
| Curadoria Web independente | Implementada | Editor nativo de polígonos, zoom/pan, CLAHE, Sobel, detalhe, vetores base→ápice, marcos, rascunhos, revisão e histórico |
| Piloto independente de dez imagens | Iniciado | Propostas assistidas de caráter exploratório; não aprovadas como referência anatômica |
| Atlas visual registrado em ultrassom | Integração inicial implementada | Referência raster com proveniência declarada, registro afim por marcos e controles de escala/rotação/translação/opacidade; ainda sem TPS nem auditoria completa R1–R7 |

Documentação: [G8 atlas e resolução](docs/wiki/g8-atlas-resolucao.md), [G9 complementaridade](docs/wiki/g9-complementaridade.md), [G10 supervisão parcial](docs/wiki/g10-anatomia-parcial.md), [Curadoria independente](docs/wiki/g10-curadoria-anatomica.md).

## 2. Ponto atual — curadoria anatômica independente

**Prioridade P0: concluir o protocolo de anotação e a ferramenta de atlas deformável antes de escalar ou retreinar.**

O ultrassom original é a matriz fixa: preservar resolução, coordenadas e valores de pixel; armazenar seu hash. Somente a referência anatômica se move/deforma. A figura ilustrativa serve de guia, não de verdade pixel a pixel. A orientação hilar é relativa a cada corte, não fixada para baixo ou direita.

### Regras operacionais R1–R7

1. **Contorno renal:** nenhuma classe intrarrenal pode sair da ROI renal anotada. Definir explicitamente o limite na região hilar. Continuidade extrarrenal, se visível, é contexto separado, nunca CEC intrarrenal automaticamente.
2. **Periferia:** o córtex acompanha a superfície interna renal fora do hilo; investigar faixas perdidas e não excluir tecido pela máscara inicial.
3. **Continuidade:** não deixar lacunas artificiais entre contorno e córtex. Se a evidência for insuficiente, manter incerteza explícita; não preencher automaticamente como córtex.
4. **Bertin:** prolongamentos corticais entre pirâmides integram a classe cortical final. Permitir córtex sem subtipo definido.
5. **Pirâmides:** base orientada para córtex, ápice para papila/cálice; relação suave e dependente do plano observado. Não impor número, forma triangular ou conexão visível em todos os cortes.
6. **Hilo/CEC:** respeitar a abertura hilar e a possível continuidade do seio renal com a região hilar. O CEC é a região ecogênica central agregada, não apenas cálices; não inventar saída, ureter ou papilas.
7. **Incerteza:** parênquima não resolvido (córtex ou medula) é distinto de tecido renal de classe desconhecida (pode incluir CEC); nenhum deles vira fundo ou rótulo cortical por exclusão.

Notação: R = rim, Cp = córtex periférico, B = Bertin, Cs = córtex sem subtipo, M = medula, E = CEC, U = união das regiões intrarrenais incertas. C = Cp ∪ B ∪ Cs; R = C ∪ M ∪ E ∪ U. Classes terminais disjuntas. Cobertura de representação de R = 100%, NÃO 100% de classificação confirmada. Fundo fora da região renal somente após revisão do contorno.

Ordem: contorno → polos/hilo → CEC → pirâmides → Bertin → periferia → auditoria. Não forçar rótulo quando a imagem não sustenta a estrutura.

## 3. Próximos passos — ordem de execução

### P0 — Curadoria Web: atlas e auditoria (em andamento)
- [x] Integrar atlas móvel sobre ultrassom fixo no módulo /anatomia.html existente, sem novo aplicativo (registro afim inicial por marcos).
- [x] Importar referência raster PNG/JPEG com origem, versão, licença declarada e hash; a camada é marcada como guia visual, não rótulo clínico. [ ] Importar vetores/máscaras e verificar licença/origem.
- [x] Ajuste inicial por opacidade, translação, escala, rotação e três ou quatro correspondências entre contorno, polos e hilo/CEC; há controles para zerar ajustes. [ ] Histórico de desfazer/reaplicar registro.
- [x] Registro afim inicial somente do atlas; rejeitar correspondências colineares e parâmetros fora dos limites. [ ] TPS/deformável opcional; validar erros dos marcos, dobra/inversão e extrapolação.
- [ ] Exibir três estados distintos: atlas projetado, proposta baseada em evidências do ultrassom e revisão humana. Proibir aprovação automática e promoção de atlas a verdade anatômica.
- [ ] Implementar regras R1–R7 na auditoria: lacunas, sobreposição, exterior, perímetro cortical não justificado, orientação hilar e vetores medulares, áreas indeterminadas e proveniência.
- [ ] Tornar desconhecido interno visível, distinguindo parênquima não resolvido de classe desconhecida; 100% de cobertura representacional, 0% sobreposição e 0% classe intrarrenal fora de R. Continuidade e orientação como alertas revisáveis, não restrições universais.
- [ ] Corrigir eventuais lacunas no desenho sem apagar a incerteza; nunca usar preenchimento por exclusão como aprovação automática.
- [ ] Testar API, navegador, coordenadas nativas, salvamento, reabertura, exportação e invariância da imagem. Testes anteriores foram publicados, execução local ainda deve ser registrada.

### P1 — Piloto independente e anotação assistida (em andamento)
- [ ] Revisar as 10 imagens do piloto dentro da Curadoria Web; confrontar atlas e original. Registrar abstenção quando o contorno ou a anatomia não for distinguível.
- [ ] Integrar IA multimodal opcional, com consentimento e imagens desidentificadas; propostas editáveis e versionadas, sem envio externo automático. Usar polígonos em coordenadas nativas e registrar incerteza, fonte/modelo e revisão.
- [ ] Definir protocolo de revisão por estrutura e manual de anotação; buscar avaliação de profissional qualificado para amostra independente. Sem isso, apresentar como referência exploratória, não verdade clínica.
- [ ] Medir concordância, cobertura, erros sistemáticos e viés de seleção por intensidade; avaliar imagens com diferentes planos, qualidades e ecogenicidades.
- [ ] Expandir 10 → 25 → 50 → 234 imagens de treino somente após verificar os critérios do piloto. Curadoria da validação e teste separada, sem ajustar método com teste.
- [ ] Exportar conjunto independente versionado (imagem, rim, subtipos corticais, pirâmides, CEC, conjuntos de classes permitidas, incerteza, marcos e proveniência). Excluir rascunhos/propostas não revisados.

### P2 — Novo treinamento anatômico (pendente)
- [ ] G9a/b: consolidar diagnósticos históricos; usar evidência para definir isolamento adaptável sem perder córtex. Não transportar rótulos legados ao treino independente.
- [ ] Treinar segmentador renal novo; produzir predições OOF por exame para treinar etapas seguintes sem máscaras privilegiadas.
- [ ] Estabelecer baselines na nova referência (modelos convencionais e quatro especialistas). Usar inicialização aleatória ou pesos genéricos não treinados em A1/A2; documentar.
- [ ] G10a/b/c: especialização cortical periférica e Bertin, contorno/parênquima, orientação; cabeças auxiliares com supervisão parcial e mascaramento de desconhecidos.
- [ ] G10d: grafo cooperativo E1 contorno, E2 córtex periférico, E3 Bertin, E4 pirâmides, E5 CEC, E6 parênquima, E7 orientação, E8 interfaces. Oito especialistas como hipótese a comparar, não ótimo estabelecido.
- [ ] Reconstruir atlas exclusivamente com a nova referência de treino, com exclusão de exame/fold e auditoria de doadores. Guias suaves; permitir ROI ampliada e correção de contorno.
- [ ] G10e: treinamento integrado de backbone, roteador, especialistas e cooperação. Preservar experimentos antigos e fixar seeds 42/123/2026, comparação por exame e orçamento GPU.
- [ ] G10f: robustez fotométrica (brilho, contraste, gama) e ablação de intensidade/atlas/grafo; consistência anatômica sem inventar tecido. Comparar capacidade e custo, não atribuir ganho a um único fator sem ablação.
- [ ] Avaliar Dice/IoU, precisão/recall por classe, fronteira, cobertura cortical, falsos positivos em medula, incerteza seletiva, orientação e desempenho por plano. Selecionar checkpoint na validação independente; teste final bloqueado até congelar protocolo.

### P3 — Caracterização cortical e dissertação (pendente)
- [ ] Medir ecogenicidade, textura e heterogeneidade na imagem original, não no CLAHE. Espessura física apenas com escala válida e limites distinguíveis.
- [ ] Comparar máscaras próprias e referências humanas; medir sensibilidade dos descritores a incerteza, erro de ROI, ganho e intensidade. Quando córtex não distinguível, reportar análise parenquimatosa separadamente.
- [ ] Validar associação clínica somente se houver dados/referências adequadas; não inferir diagnóstico de fibrose por brilho isolado.
- [ ] Consolidar experimentos reprodutíveis, ablações, limitações, referências e redação. Diferenciar comparação histórica sob ontologia antiga de desempenho na referência própria.
- [ ] Reconstrução 3D permanece frente complementar, não requisito nem inferência de tecido fora do plano observado.

## 4. Critérios para avançar

P0 → P1: original preservado, registro controlável, auditoria funcional, propostas separadas de revisões, testes executados.
P1 → P2: protocolo estável e dataset próprio revisado, separação por exame e supervisão parcial verificada; avaliação especializada quando disponível, limitações explicitadas.
P2 → P3: benchmark independente com resultados reproduzíveis e análise de erros; demonstrar robustez anatômica, não só maximizar Dice.
P3: caracterização quantitativa com validade metodológica e limites clínicos explícitos.

**Próxima tarefa concreta:** completar a auditoria R1–R7 e as verificações do registro (erro dos marcos, extrapolação e TPS opcional) antes de expandir o piloto e retreinar.

## G11 — Percepção espectral (01/01/2027)

Integração inicial de Wiener/FFT experimental nas duas telas, sliders dinâmicos e quatro canais opcionais no G7Wide. Preservar originais. G10 permanece anatomia independente. Próximos passos: auditar artefatos, construir treinador independente e testar G11a–f com anotações próprias aprovadas. [Protocolo e referências](docs/wiki/g11-percepcao-espectral.md).
