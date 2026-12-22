# G6h.2a — Diagnóstico do treinamento e seleção

O G6h.1/H1c terminou nas três sementes. Os 12 arquivos do relatório
recebido correspondem ao manifesto complete.json. Os dois refinamentos
tiveram métricas individuais e agregadas iguais às do G6g_individual.
IoU cortical soft_49: 43,531% (peso igual por exame) e 43,295% (peso
igual por imagem). IoU médio: 55,883% e 55,694%, respectivamente.
MAE médio dos leitores: intensidade média 4,764; P90 6,611.
Não promover G6h.1. Isso não prova identidade pixel a pixel nem
permite identificar a época selecionada apenas pelo relatório final.

## Auditoria implementada

- Lê os seis history.csv, summary.json, protocol.json e arquivos
  selados em family_g_11 e verifica sua associação ao relatório final,
  ao código utilizado e às máscaras G6g registradas pelo H1b.
- Reproduz a salvaguarda A1 (IoU medular e CEC não inferior ao baseline
  menos 0,005, separadamente) e a seleção de maior IoU cortical
  admissível, incluindo a época zero. Não modifica a seleção.
- Registra a melhor época treinada sem restrição, diferenças em pontos
  percentuais de IoU, épocas com ganho, ganhos bloqueados/admissíveis,
  perda inicial/final e época escolhida. Compara as máscaras finais
  decodificadas pixel a pixel com a referência congelada.
- Ausência de ganho de IoU não demonstra ausência de aprendizado.
  Ganho bloqueado pela salvaguarda indica um trade-off, não motivo
  automático para relaxar a restrição. Não classifica fibrose.

## Execução

    .venv\Scripts\python.exe -m src.segmentation.experiments.g6h2_audit

CPU; não requer reexecutar G6g ou G6h.1. Preservar todos os arquivos
selados anteriores. Saída: results/family_g_11/diagnostic_g6h2a/
com diagnosis.csv, history.csv, mask_changes.csv, protocol.json e
complete.json. Enviar diagnosis.csv, history.csv e protocol.json.
A execução real depende dos históricos/checkpoints locais.
Dois testes sintéticos de seleção passaram.

G6h.2b (recuperação interna) permanece condicionado ao diagnóstico.
Em paralelo, H2a já está implementado para estudar as medidas que
interessam ao objetivo principal. Não alterar a cápsula ou treinar
novo refinador sem verificar os erros. Nenhum novo acesso ao teste.

## Resultado da auditoria real

Seis runs G6h1, quatro épocas treinadas por run, 0/24 com
ganho de IoU cortical. Todos selecionaram época zero e as
300 máscaras finais conferem pixel a pixel com G6g_individual.
Melhores diferenças treinadas entre -1,060 e -0,312 p.p.
A função de perda diminuiu em todos os runs, mas sem ganho
geométrico de validação. Nenhum ganho bloqueado pela salvaguarda.
Não relaxar a restrição com essa justificativa. Próximo ensaio:
[G6h.2b](G6h2b.md), sem novo treinamento.
