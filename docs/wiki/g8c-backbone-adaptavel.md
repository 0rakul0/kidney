# G8c — descongelamento controlado do AC-MoE

A G8c preserva arquitetura G7f, supervisão G8b, guia multiatlas e cápsula predita. Cada braço parte do mesmo G3b-F8 de sua seed, com adaptador inicializado como identidade residual, não de um checkpoint G8b selecionado.

| Braço | Grupos adicionais treináveis |
|---|---|
| G8c1 | router |
| G8c2 | experts (quatro especialistas) |
| G8c3 | último estágio dos dois ConvNeXt e último estágio Swin |
| G8c4 | união prespecificada dos grupos anteriores |

Os demais módulos, inclusive decoder, projeções, fusão, estágios iniciais e pesos do atlas, permanecem congelados. O G3b permanece em modo eval para desabilitar stochastic depth/dropout e atualizações de estatísticas, mas agora permite autograd. A captura mantém os tensores no grafo; hooks temporários são removidos após o forward. Não há alteração do roteador anatômico explícito nem do alpha 0,5.

## Protocolo

- 234 imagens de treino, 50 de validação, separação por exame, sem teste.
- FP32, batch 1, 10 épocas, seeds 42/123/2026.
- AdamW: adaptador 3e-4, módulos descongelados 3e-5 (hipótese fixa).
- Mesma função de perda G8b e seleção pelo IoU médio A1, incluindo época zero.
- A primeira iteração de cada época verifica gradiente finito e não nulo por grupo, sem gradientes nos parâmetros congelados. A norma da alteração de cada grupo em relação à inicialização é registrada por época, junto à memória CUDA alocada e reservada.
- A comparação é com G8b. G8c4 é combinação predefinida, não seleção pós-hoc dos melhores grupos.

## Executar no PowerShell

```powershell
git pull --ff-only origin main
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_g8c_adaptive.py" -v
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8c_train --arm G8c1 --all-seeds
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8c_train --arm G8c2 --all-seeds
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8c_train --arm G8c3 --all-seeds
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8c_train --arm G8c4 --all-seeds
```

Alternativamente, --all-arms --all-seeds executa as quatro variantes sequencialmente. Rodadas interrompidas podem ser retomadas com o mesmo protocolo.

Resultados em results/family_g_17/adaptive, ZIPs em exports. O arquivo best_adapter.pth mantém o nome legado para o exportador, mas contém também os parâmetros descongelados do G3b. Para reconstruir o modelo, carregar primeiro o G3b original verificado pelo SHA-256 do protocolo, instanciar G8AdaptiveFamily(base, arm) e chamar restore_trainable com o checkpoint. Não carregar como G7WideFamily isolado.

A cápsula manual oracle, reconstrução multiatlas A3 e refinamento espacial continuam experimentos distintos, não implementados nesta etapa. O consumo real de VRAM e a melhoria de segmentação precisam ser avaliados; não se assume ganho.
