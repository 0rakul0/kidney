# G8-O, G8d e G8e — isolamento, atlas e resolução

Referência comum: G8c1 (roteador original adaptável, 16 canais, largura 64, supervisão G8b). G8d/e reiniciam do G3b original com adaptador residual zero, não de um checkpoint escolhido da G8c1. Mantêm split 234/50, seeds 42/123/2026, 10 épocas, batch 1, FP32, LR adaptador 3e-4 e roteador 3e-5. A seleção continua pelo IoU médio A1, incluindo época zero. Teste independente não acessado.

## Oracle (G8-O)

Inferência somente nos 50 casos de validação. Reutiliza os melhores checkpoints G8c1 e verifica o replay da predição original contra o CSV de validação. Compara cápsula predita e cápsula manual A1, refazendo crop, CLAHE, mapas, geometria e consulta multiatlas com a segunda máscara. Os doadores são exclusivamente do treino (biblioteca original A1/A2). Reporta cobertura de cada tecido por cápsula, IoU de cápsula e Dice/IoU intrarrenal A1/A2/soft. A cobertura é um limite superior de recall imposto pelo recorte, não uma previsão de desempenho. A condição manual altera conjuntamente entradas, registro e suporte; não é uma ablação isolada do recorte. É privilegiada e não corresponde ao uso clínico. Não reusar resultados de validação oracle para treinar.

## G8d

G8c1 com guia de consenso estrito. Doadores pareados com todos os tecidos de concordância válidos após recorte são elegíveis. Exclui exames e folds de treino correspondentes à consulta; validação usa apenas doadores de treino. Mantém K=3, deformação, seleção por imagem e cápsula predita. A falta de concordância gera ausência de voto, não tecido de fundo. A mudança também pode modificar a população elegível de doadores; consultar atlas_library.csv, atlas_donors.csv e atlas_registration.csv.

## G8e

Usa o atlas original e acrescenta um cabeçote cooperativo de refinamento a G8c1, não substitui os quatro especialistas originais. Entradas: 16 descritores perceptivos em resolução nativa, 3 canais de entrada, 7 planos atlas, 4 probabilidades da segmentação, 4 evidências auxiliares, 4 gates. Contexto de largura 32; quatro especialistas de largura 16; atenção entre pares e correções residuais limitadas à cápsula. Mesmo número de parâmetros em todos os braços, alterando apenas a grade:
- G8e0: 1/8 (controle adicional do novo cabeçote).
- G8e1: 1/4.
- G8e2: 1/2.
- G8e3: 1/1.

A resolução nativa se refere ao processamento do cabeçote na ROI original, não ao aumento de resolução do ultrassom. O roteamento existente é interpolado e não recebe um roteador independente em alta resolução. O backbone mantém o decoder e encoders congelados. A regularização L1 considera a correção combinada dos dois adaptadores. G8e0 vs G8e1/2/3 isola a grade do novo cabeçote; G8c1 vs G8e0 mede a adição do cabeçote. G8f (combinação de melhores estratégias) aguarda os resultados, não está implementado.

## Execução

```powershell
git pull --ff-only origin main
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_g8de_spatial.py" -v
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8_oracle
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8_atlas_a3
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8de_train --arm G8d --all-seeds
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8de_train --arm G8e0 --all-seeds
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8de_train --arm G8e1 --all-seeds
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8de_train --arm G8e2 --all-seeds
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g8de_train --arm G8e3 --all-seeds
```

G8d prepara automaticamente o atlas caso ainda não exista. Treinamentos permitem retomada com protocolo idêntico. --all-arms --all-seeds executa os cinco braços; testar G8e3 com uma seed antes de repetir caso haja limitação de memória. Oracle exige os checkpoints G8c1 completos e um diretório de saída novo. Resultados: results/family_g_17/oracle/G8O_resultados.zip e results/family_g_17/atlas_spatial/exports. A nova biblioteca fica em results/family_g_17/atlas_a3. Para restaurar G8d, usar G8AdaptiveFamily(base,"G8c1"), guia A3 e restore_trainable. Para G8e, usar G8SpatialFamily(base,arm), guia original e restore_trainable. Sempre verificar o hash do G3b e checkpoint.
