# Família G — orientação anatômica adaptativa

Extensão experimental dos modelos F5 e F8, sem substituir os baselines, a aplicação ou os checkpoints anteriores. Não utiliza as 51 imagens de teste.

## Executar na raiz do projeto (PowerShell, ambiente .venv existente)

```powershell
.venv\Scripts\python.exe -m pytest tests/test_anatomical_atlas.py -q
.venv\Scripts\python.exe -m src.segmentation.experiments.g1_g2_atlas --atlas-only
.venv\Scripts\python.exe -m src.segmentation.experiments.g1_g2_atlas --alpha 0.5
.venv\Scripts\python.exe -m src.segmentation.experiments.g3_train_atlas_guided 8 --seed 42 --alpha 0.5
```

G1 mede o atlas isolado e exporta mapas, sobreposições e suporte espacial.
G2 compara F5/F8 congelados com os mesmos pesos e o roteamento orientado pelo atlas.
G3 treina do zero a mesma arquitetura com o prior aplicado aos logits do roteador, mantendo a destilação, o consenso humano, as perdas auxiliares e as sementes existentes.
Repetir G3 para os braços 5 e 8 e sementes 42, 123 e 2026. Alpha=0 é o controle neutro. Alpha=0.5 é uma escolha exploratória, não um parâmetro validado.

## Geometria

PCA da cápsula prevista, normalização afim de extensão e combinação ponderada de quatro hipóteses de sinais/espelhamento. O atlas é projetado no recorte nativo; a imagem original não é rotacionada. A confiança depende da compatibilidade geométrica, cobertura anotada e estabilidade do eixo principal. Não é probabilidade calibrada. Os grupos compacto/alongado são geométricos, não classificações clínicas de plano de aquisição. Um atlas geral é o fallback. Não há registro deformável nesta versão.

As máscaras internas seguem a codificação local 0 fundo/desconhecido, 1 córtex, 2 medula, 3 CEC. O atlas usa leitores completos, com fallback para um leitor completo; pixels internos não anotados não são votos negativos. Os exames recebem peso total igual, incluindo imagens repetidas. Bordas são interfaces entre classes anotadas. Não há segmentação individual de pirâmides.

## Independência e controle

O atlas global utiliza somente as 234 imagens de treino do protocolo original. Cada imagem de treino usa um atlas que exclui o seu fold de exames. As 50 imagens de validação usam o atlas global. Nenhuma referência interna da imagem avaliada é usada para registrar o atlas. A cápsula OOF prevista permanece fixa. As saídas continuam restritas a ela; recuperação fora da cápsula fica para um estudo separado.

Os resultados locais em results/family_g_01 incluem NPZ, hashes de fontes, mapas, métricas por leitor e consenso, e protocolos. Não publicar identificadores ou imagens clínicas. Usar outro --root para repetir sem sobrescrever. G3 salva o estado do wrapper (chaves base.*); para inferência, instanciar AtlasGuided(FamilyF(arm), atlas.load(caminho_all_npz), alpha) com o alpha do protocolo e carregar best.pth. Conferir hashes do atlas e do checkpoint. O wrapper usa um hook temporário, destinado à execução sequencial, não a serviço concorrente.

Pré-requisitos: dados e manifestos locais usados pelos experimentos F, results/native_capsule_04, results/native_parents_01, results/distill_native_07 e checkpoints F5/F8 das séries f11_f14_01 e f7_f10_01. Os comandos de treino requerem CUDA e as dependências originais. Os resultados de G1–G3 ainda precisam ser gerados e analisados. Não promover o modelo antes da comparação pareada e da avaliação independente.
