# Família G8 — supervisão consciente da divergência interanotadores

A3 é uma referência derivada da concordância de A1 e A2, não um terceiro leitor independente. A G8 não altera as máscaras A3 nem substitui as anotações humanas.

## Experimentos iniciais

| Variante | Arquitetura | Peso de discordância | Peso relativo cortical |
|---|---|---:|---:|
| G7f (comparador já treinado) | 16 canais, largura 64, especialistas 32 | 0 | 1 |
| G8a | mesma | 0,5 | 1 |
| G8b | mesma | 0,5 | 2 |

G8a/b preservam o G3b congelado, o multiatlas, o split 234/50 por exame, batch 1, FP32, AdamW com LR 0,0003, 10 épocas e seeds 42/123/2026. A seleção permanece pelo IoU médio de primeiro plano em A1 na validação, incluindo a época zero. O teste não é acessado.

- Concordância de tecido dentro das duas cápsulas e da ROI renal predita: alvo one-hot, peso 1.
- Discordância entre duas classes intrarrenais válidas dentro das duas cápsulas e da ROI: distribuição 0,5/0,5, peso 0,5.
- Ausência de rótulo intrarrenal, discordância de cápsula ou tecido fora da ROI predita: sem supervisão positiva; não converter em fundo.
- Fundo fora das duas cápsulas: peso 1.
- A2 incompleto: fallback explícito A1, sem declarar consenso.
- G8b dobra o peso relativo do córtex tanto no Dice multiclasse quanto nas perdas auxiliares dos especialistas, com normalização da soma dos pesos. O valor 2 é uma hipótese experimental fixa, não um peso clinicamente calibrado.
- Perda de interfaces: média das evidências dos leitores, com vizinhanças desconhecidas excluídas e confiança mínima local. A regularização residual L1 continua em toda a ROI.

A G8a altera tanto a recuperação de discordâncias quanto o tratamento local das interfaces; portanto, G7f × G8a mede o efeito conjunto da nova supervisão. G8a × G8b isola o peso cortical.

## Execução (PowerShell)

```powershell
git pull --ff-only origin main
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_g8_supervision.py" -v
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8_train --arm G8a --all-seeds
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8_train --arm G8b --all-seeds
```

Resultados isolados em results/family_g_17. A auditoria a3_audit.csv registra cobertura forte, recuperação probabilística, áreas ignoradas e massa efetiva de supervisão por classe. Os ZIPs são exportados automaticamente após completar as sementes.

## Etapas condicionadas à avaliação

G8c: descongelamento parcial do backbone (comparação com G8b).
G8d: reconstrução do multiatlas com referência de consenso e prevenção de vazamento por exame.
G8e: refinamento espacial em resolução mais alta.
As três etapas não estão implementadas nesta rodada. Avaliar primeiro Dice/IoU cortical, métricas de medula/CEC, A1/A2/soft, estabilidade entre seeds e custo computacional. A concordância entre leitores não comprova acurácia anatômica.
