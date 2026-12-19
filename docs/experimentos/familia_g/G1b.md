# G1b / G2b — seleção local de atlas anatômicos

O G1 global produziu regiões concêntricas pela média de muitos contornos e hipóteses de orientação. O G1b preserva o G1 como baseline e usa uma pequena biblioteca de exames anotados similares, sem desenhar pirâmides artificiais.

Na raiz do projeto:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_anatomical_multiatlas.py -q
.venv\Scripts\python.exe -m src.segmentation.experiments.g1b_multiatlas --k 3
.venv\Scripts\python.exe -m src.segmentation.experiments.g1b_multiatlas --k 3 --affine-only
.venv\Scripts\python.exe -m src.segmentation.experiments.g1b_multiatlas --k 1
.venv\Scripts\python.exe -m src.segmentation.experiments.g1b_multiatlas --k 3 --with-models
```

Resultados em results/family_g_02, em subpastas distintas. O comando padrão testa G1b com três exames doadores. --affine-only separa o efeito do registro deformável. --k 1 é um controle de preservação de detalhes. --with-models executa também G2b com F5/F8 congelados e alpha=0.5. Não sobrescreve os resultados do G1 nem muda os checkpoints. G3 permanece inalterado até validação da nova abordagem.

O ranking considera Dice do contorno (0,65), similaridade de padrão de intensidade suavizado (0,20) e razão dos eixos (0,15). Testa quatro orientações/espelhamentos, seleciona um exemplo por exame e pondera os primeiros k. A intensidade é usada só para seleção doador, não como critério de diagnóstico. O campo local limitado é calculado nas transformadas de distância das cápsulas, com rejeição de Jacobiano <=0,2 ou sem melhora do Dice de contorno. O alinhamento externo não garante acerto interno. Mapa de suporte reduz influência de correspondências ambíguas; a variante support20 mede abstenção com limiar exploratório de 0,20, não calibrado.

Somente os 234 casos de treino podem fornecer anotações. A validação usa os mesmos 50 casos; 49 pares completos para votes_49. Teste final não acessado. Nenhuma anotação do caso avaliado entra na seleção ou registro. A função project permite excluir todo o fold para futuro treinamento. A construção atual não infere o plano clínico; o formato do rim varia conforme o corte. Não há rótulos individuais de pirâmides nem garantia de recuperar a topologia verdadeira.

library.csv registra hashes das fontes; donors.csv registra escolhas, orientações, similaridades e Dice antes/depois do registro. registration.csv, metrics.csv, summary.csv e protocol.json permitem auditar resultados; previews/ mostra as probabilidades projetadas no recorte original. Não publicar esses dados por exame. Os hiperparâmetros são hipóteses exploratórias. Compare as métricas na mesma referência votes_49 e os casos visualmente antes de selecionar G1b ou G2b para treinamento.
