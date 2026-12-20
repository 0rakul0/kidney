# G6b — refinamento cortical bidirecional e seletivo

O G6 original adicionou muitos pixels sem correspondência cortical. Nas sementes 42, 123 e 2026, a precisão agregada da recuperação contra A1 foi 13,93%, 14,56% e 12,35%, respectivamente. G6b mantém G3b-F8 como controle congelado e não modifica G5, G6 ou os resultados anteriores.

## Executar (PowerShell, raiz do projeto)

```powershell
git pull --ff-only origin main
.venv\Scripts\python.exe -m pytest tests/test_g6b.py -v
.venv\Scripts\python.exe -m src.segmentation.experiments.g6b_experiment
```

Sem argumentos, executa a semente 42 e gera o relatório automaticamente. Para consolidar as três sementes:

```powershell
.venv\Scripts\python.exe -m src.segmentation.experiments.g6b_experiment --all-seeds
```

Usa os pesos G3b-F8 e o cache de results/family_g_03; nenhum desses modelos será treinado novamente. Cada fold do novo especialista tem um resume.pth atômico por época completa. Repetir o mesmo comando após interrupção. Não retoma uma época parcialmente executada. Runs concluídos são verificados e pulados. Usar --root diferente para protocolos novos. Requer CUDA e os artefatos locais anteriores.

## Arquitetura e decisões

A rede auxiliar dilatada trabalha na grade nativa, com cinco canais: imagem, CLAHE, cápsula binária, distância assinada e faixa bidirecional elegível. As duas saídas são evidência de córtex e evidência de exterior da cápsula anotada. Córtex não anotado no interior manual é desconhecido para o primeiro canal. O segundo canal usa a anotação da cápsula. A1 é sempre utilizado; A2 entra quando o par está completo. Os rótulos de medula e CEC são protegidos na composição final.

Loss por cabeça: Tversky com pesos de falso positivo 0,7 e falso negativo 0,3, BCE ponderada para negativos, e termo de mineração online dos 20% negativos conhecidos de maior BCE (peso 0,25). AdamW, lr 0,001, weight decay 0,01, lote 1, FP32, espelhamento horizontal conjunto, oito épocas fixas. Não há seleção de época usando as imagens de calibração ou validação. Os oito ciclos são uma escolha inicial, não uma conclusão empírica.

A faixa interna/externa corresponde a 18% do raio equivalente da cápsula, limitada a 4–32 pixels nativos. Adições requerem evidência simultânea de córtex e não exterior; remoções requerem evidência de exterior e baixa evidência cortical. Os escores são min(p_cortex,1-p_exterior) e min(p_exterior,1-p_cortex), respectivamente; não são probabilidades calibradas. Uma adição precisa estar conectada ao córtex previsto restante; uma remoção só pode afetar classe 1 na faixa interna em contato com o exterior. Não permite eliminar ou dividir um componente da cápsula binária de referência durante a remoção. Cada ação é rejeitada se exceder 5% da área da cápsula original. Esse limite é uma heurística conservadora. Não há correção do segmentador binário em si, e a falha completa de localização continua sem recuperação. A etapa native_capsule_04 exporta máscaras binárias após correções; não há mapa probabilístico equivalente da máscara final. Não são fabricadas probabilidades da cápsula original.

## Calibração exclusivamente no treino

Reutiliza os folds por exame do manifesto original. Para cada fold, treina um especialista somente nos outros folds de treino, e estima os escores para o fold excluído. Os 234 casos têm uma predição OOF do especialista. A validação de 50 imagens é reservada para avaliação; as 51 imagens de teste não são carregadas. A geometria OOF das cápsulas pré-existentes é reutilizada, não se refaz uma validação cruzada aninhada de todos os segmentadores de cápsula.

Na calibração, usa-se a cápsula binária como proxy da região candidata (todos os seus pixels internos tratados como elegíveis para uma possível remoção cortical), sem usar predições intrarrenais de modelos ajustados na própria amostra. Limiar candidato de 0,50 a 0,975. Um limiar é elegível se a proporção agregada de votos de confirmação atingir pelo menos 65% para adição ou 85% para remoção, com pelo menos 100 pixels selecionados em cinco exames distintos e 90% de cobertura de votos conhecidos. A precisão é calculada por pixels e pode ser influenciada por imagens grandes; não é uma garantia de precisão fora da amostra. Escolhe-se o limiar elegível que maximiza a soma de votos de confirmação, com preferência pelo limiar mais estrito em empate. Se nenhum passar, a ação fica desativada (1,1). No conjunto de validação, os modelos dos folds votam por maioria estrita, e as mesmas restrições de área e conectividade são reaplicadas sobre a saída G3b-F8 real. A calibração com proxy e modelo individual não garante a mesma precisão do ensemble ou da elegibilidade cortical real. Essa diferença é explicitamente avaliada.

## Saídas e avaliação

results/family_g_05/
- s42/, s123/, s2026/: fold_*/resume.pth, final.pth, history.csv, protocol.json; thresholds.json, calibration.csv, calibration_folds.csv, recovery.csv, metrics.csv, masks/, edits/, previews/, complete.json.
- report/: summary.csv, contrasts.csv, protocol.json.

Comparações: G3b, G6b_add (somente adições seletivas), G6b (adições + remoções). Máscaras exportadas na grade original; edits/ indica adições em verde e remoções em vermelho. recovery.csv registra adições, discordância com a referência cortical, remoções fora da cápsula manual, remoções de córtex anotado e IoU cortical antes/depois. A discordância com o leitor não equivale a erro clínico confirmado. O relatório usa A1_50, A2_49, soft_49, sementes pareadas e bootstrap de 10 mil reamostragens por exame. Inferências exploratórias, sem ajuste de multiplicidade. Não publicar imagens, anotações ou identificadores de exame. Cinco testes sintéticos do núcleo aprovados; a execução integrada e o desempenho real devem ser verificados localmente.
