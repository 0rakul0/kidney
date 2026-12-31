# Dice e IoU na validação renal

O relatório de comparação usa máscaras binárias por estrutura e imagem na grade nativa. A média por imagem dá o mesmo peso a cada imagem. O Dice global de junho soma pixels antes da divisão e continua identificado como histórico. O relatório não altera a seleção de checkpoints, a função de perda ou o teste reservado.

Para reproduzir a avaliação de G7 e G8, execute na raiz do projeto

```powershell
.venv\Scripts\python.exe -m src.segmentation.experiments.kidneyus_validation
```

Os arquivos `results/kidneyus_validation/per_seed.csv` e `summary.csv` registram os resultados por execução e a média com desvio padrão amostral entre as sementes 42, 123 e 2026. Cada semente usa a época já selecionada com A1. Esse desvio mede a variação entre treinamentos. Para inferência estatística, é preciso considerar o agrupamento por exame.

## Método

- Para cada par de máscaras P e R, calcular Dice = 2|P ∩ R| / (|P| + |R|) e IoU = |P ∩ R| / |P ∪ R|. Agregar cada métrica separadamente. Converter um Dice médio em IoU dá em geral um resultado diferente.
- O [avaliador KidneyUS](https://github.com/rsingla92/kidneyUS/blob/main/src/tools/metric_utils.py) usa média por imagem e quatro estruturas para o Dice. A [função de Dice](https://github.com/rsingla92/kidneyUS/blob/main/src/tools/variability_shared.py) atribui 1 a duas máscaras vazias. O [Jaccard do nnU-Net v1](https://github.com/MIC-DKFZ/nnUNet/blob/nnunetv1/nnunet/evaluation/metrics.py) é indefinido nesse caso. Aqui exigimos referência completa e excluímos anotações ausentes antes de calcular as métricas. Uma predição vazia diante de referência positiva recebe zero. Não aplicar automaticamente essa regra a pixels desconhecidos da G10.
- Os CSVs de validação já contêm Dice e IoU por imagem das três estruturas internas. O relatório verifica a consistência de cada par e calcula a cápsula prevista native04 contra cada leitor. A média internal3 inclui córtex, medula e CEC. kidneyus4 acrescenta cápsula, com pesos iguais. A extensão para quatro classes de IoU é uma escolha local.
- A1_50 contém a validação original. A1_paired49 e A2_49 usam as mesmas 49 imagens com todas as estruturas anotadas. A diferença entre leitores também pode refletir a seleção de checkpoints em A1.
- [Singla et al.](https://arxiv.org/pdf/2206.06657) usaram divisão 80/20 e ensemble de cinco folds. [MAT-UNet, seções 3.1 a 3.4](https://www.mdpi.com/2075-4418/15/15/1978) usou o segundo especialista e divisão aleatória 226/32/65 para estruturas internas, com tarefa separada de cápsula. O artigo informa as fórmulas, mas não explicita todos os detalhes da agregação. A comparação externa é descritiva. A reprodução do protocolo completo exigiria os mesmos casos, processamento, rótulos e divisão.
