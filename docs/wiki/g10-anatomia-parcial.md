# G10 — Especialização anatômica e possível viés compartilhado dos leitores

As colunas de Bertin são prolongamentos do córtex entre as pirâmides medulares, não uma classe de tecido medular. Ver https://www.ncbi.nlm.nih.gov/books/NBK482385/ e https://pmc.ncbi.nlm.nih.gov/articles/PMC6656660/. A documentação do Open Kidney Ultrasound Dataset (https://arxiv.org/abs/2206.06657) reconhece dificuldades de delimitação corticomedular. Não afirma explicitamente que todas as colunas de Bertin foram incluídas na medula. A observação local é uma hipótese a auditar, não erro demonstrado dos autores.

## Preservação das referências

A1, A2, A3, atlas e checkpoints anteriores permanecem inalterados. A3 é concordância, não verdade anatômica independente. A G10 cria uma representação experimental de conjuntos de classes permitidas:

- 1: fundo conhecido (fora da união das cápsulas dos dois leitores).
- 2: córtex legado concordante, ainda uma referência provisória.
- 4: medula confirmada em revisão ou controle legado.
- 8: CEC concordante.
- 6: parênquima com classe cortical/medular não determinada, incluindo medula legada concordante no braço de relaxamento e discordância córtex/medula.
- 0: desconhecido (sem supervisão).

Em casos sem segundo leitor válido, A1 é fonte individual, explicitamente identificada. Nenhum pixel é convertido automaticamente de medula para córtex. A perda parcial é -log da soma das probabilidades das classes permitidas. Sua utilização exige adaptar também Dice, perdas auxiliares, interfaces, votos de atlas, roteamento e seleção de checkpoints; não basta acrescentá-la à perda antiga. O alvo parcial não identifica por si só as pirâmides nem separa córtex periférico de colunas de Bertin.

## Auditoria

```powershell
git pull --ff-only origin main
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_g10_partial_anatomy.py" -v
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g10_audit
```

Resultados em results/family_g_19/audit/G10_auditoria.zip. Inclui contagens por imagem, conectividade descritiva das máscaras medulares, área ambígua e lista priorizada de treino. Os 25 painéis iniciais de treino permanecem locais em review_train; aumentar com --previews N e diretório de saída novo --root. Não há imagens de validação na fila. A conectividade e a área não são detectores de colunas de Bertin. Não exporta imagens ao ZIP. As métricas de validação legadas permanecem comparáveis apenas sob sua ontologia original.

## Próximas etapas

1. Revisão focalizada da fila de treino na Curadoria Web; marcar córtex periférico, prolongamentos corticais e pirâmides somente quando distinguíveis. Manter parênquima não resolvido. A interface específica e o importador de revisões ainda não estão implementados.
2. Criar uma referência de curadoria anatômica separada do A3, com proveniência, certeza e avaliador qualificado. Reservar exames de avaliação independentes da curadoria de treino. Não ajustar hiperparâmetros com o teste.
3. G10a: especialistas periférico e interno com união cortical, sem supervisionar a separação com pseudo-rótulos geométricos. Sem referências específicas, a especialização é latente, não identificação comprovada de Bertin.
4. G10b/c/d: contorno, parênquima e orientação, grafo de oito especialistas, relações suaves e dependentes do plano de corte. Usar CEC como região central agregada; não inventar máscaras de papilas ou cálices. 
5. G10e: retreinamento integrado após validar G9 e a nova supervisão; evitar isolamento rígido que descarte córtex. G10f: ablações fotométricas e consistência anatômica. Caracterização da ecogenicidade na imagem original, avaliação de viés de seleção e comparação com referências humanas.

Nesta etapa apenas auditoria e primitivas de supervisão parcial estão implementadas; não há novo treinador nem novo grafo treinado. Testes devem ser executados no ambiente local.
