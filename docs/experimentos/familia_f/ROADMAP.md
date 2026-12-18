# Roteiro F0 a F6 · Segmentação intrarrenal

Objetivo: descobrir se representações multiescala independentes, atenção cruzada, especialistas e restrições anatômicas melhoram o córtex e as outras classes em relação a arquiteturas convencionais. Nenhum aluno usa blocos ou pesos da U-Net. A U-Net congelada permanece como um dos dois professores externos junto com DeepLab. O recorte vem do protocolo anterior, previsto fora da amostra.

| Etapa | Implementação prevista | Pergunta |
|---|---|---|
| F0 | SegFormer com encoder MiT e fusão MLP | Qual o desempenho de um Transformer hierárquico? |
| F1 | HRNet com fusões paralelas e cabeça de segmentação | A manutenção de uma grade de alta resolução beneficia o córtex? |
| F2 | ConvNeXt e projeções MLP multinível | Quanto se obtém com um extrator convolucional moderno? |
| F3 | Quatro extratores independentes, ConvNeXt em 256 e 384, Swin em 512 e CNN nativa, com fusão por concatenação | As vistas complementam a grade nativa? |
| F4 | F3 com atenção cruzada entre a vista nativa e as demais | A escolha espacial de escala melhora os resultados? |
| F5 | F4 com roteador espacial e especialistas supervisionados de córtex, medula, CEC e bordas | Os especialistas aprendem padrões distintos? |
| F6 | F5 com penalização anatômica suave para previsões externas à cápsula e contato periférico do CEC | A regularização reduz erros sem comprometer a sensibilidade? |

## Critérios comuns

1. Validar a identidade dos recortes, das anotações e dos professores. Usar as mesmas 234 imagens de treino e 50 de validação. Manter o teste reservado.
2. Fazer a média pixel a pixel dos votos humanos nos 225 casos de treino completos. Nos outros nove usar A1 e registrar a exceção. Otimizar Dice probabilístico e KL dos dois professores com temperatura 2 e peso 0,5.
3. Inicializar os alunos do zero, semente 42. Executar cinco épocas por arquitetura e medir também a inicialização. Dimensionar os módulos para a RTX 3050 de 8 GB. Congelar o protocolo antes das comparações. Registrar dimensões reais e custos. Esta rodada é uma triagem de orçamento curto. A série E partiu de pesos já treinados, o que limita a comparação entre famílias.
4. Produzir logits no tamanho nativo do recorte e restaurar cada máscara ao tamanho da imagem original. Excluir preenchimento da perda. Testar tamanhos ímpares, retropropagação, pesos salvos e restauração.
5. Escolher a época pela IoU média das três classes frente a A1. Comparar também A2 e o consenso nas 49 imagens pareadas, além das bordas, precisão e sensibilidade cortical. Guardar métricas por época e imagem, perdas, parâmetros, tamanho, memória, tempo, pesos e máscaras. Calcular diferenças pareadas com reamostragem por exame.
6. Verificar se o roteador responde à anatomia. Comparar F6 a F5 e analisar cobertura dos contornos. Antes de promover qualquer modelo, repetir candidatos com mais sementes e orçamento maior.
