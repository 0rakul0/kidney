# Curadoria Web — anotação anatômica independente

A opção **Anotação anatômica** no cabeçalho da Curadoria Renal abre /anatomia.html no mesmo servidor local. A sessão independente não usa A1/A2/A3 ou modelos renais legados; usa exclusivamente imagens originais e propostas da sessão selecionada. As antigas telas continuam disponíveis para comparação histórica.

## Abrir o piloto

O ZIP pilot10_propostas_anatomicas.zip contém manifest.json, images/, proposals/ e reviews/. Extraia para uma pasta nova dentro de annotations/independent_anatomy/. Não sobrescreva uma sessão que já tenha revisão.

PowerShell, a partir da raiz do repositório:

```powershell
git pull --ff-only origin main
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_anatomy_workspace.py" -v
Expand-Archive -LiteralPath "$HOME\Downloads\pilot10_propostas_anatomicas.zip" -DestinationPath "annotations\independent_anatomy\pilot10_curadoria"
.\.venv\Scripts\python.exe curadoria_web/app.py --anatomy-session "annotations/independent_anatomy/pilot10_curadoria"
```

Se o ZIP estiver em outra pasta, ajuste apenas o caminho de origem. A sessão anterior não é alterada. Acesse http://127.0.0.1:8765/anatomia.html ou o botão na página principal. O servidor existente precisa de seu manifesto principal de curadoria. Mantenha o bind local (127.0.0.1); não publique imagens médicas em rede sem autenticação e autorização.

## Inspeção e edição

- Original, CLAHE e gradientes Sobel com coordenadas nativas e zoom/pan sincronizados; detalhe original ampliado 4x seguindo o cursor. Gradiente é auxílio visual, não evidência de interface anatômica validada.
- Polígonos de contorno, córtex periférico, Bertin, pirâmides, CEC, parênquima não resolvido e córtex sem subtipo. Selecione classe, adicione vértices e conclua. Para corrigir uma proposta, selecione o polígono e arraste vértices.
- Marque vetores base → ápice apenas quando visíveis. Marque polos e hilo, se distinguíveis. As orientações são metadados de revisão, não alvos de treino já implementados.
- Controle de opacidade e visibilidade para preservar a leitura da imagem original. CLAHE é apenas visualização; não modifica imagens-fonte.
- Registre incerteza em observações. Salvar rascunho não equivale a aprovação. Revisão de pesquisa exige confirmação explícita, contorno não vazio, polígonos não sobrepostos e regiões internas contidas no rim. Não equivale a validação clínica. Uma edição posterior invalida a aprovação anterior e guarda histórico.
- Propostas originais permanecem intactas. Nenhum processamento automático de IA ou envio externo é acionado nesta versão.

## Exportação posterior

Quando houver revisão explícita e autorização metodológica para treinar:

```powershell
.\.venv\Scripts\python.exe -m src.segmentation.experiments.g10_independent export --root "annotations/independent_anatomy/pilot10_curadoria" --output "annotations/independent_anatomy/reviewed_v1"
```

O exportador usa apenas reviews/; drafts/ e proposals/ ficam excluídos. Pixels internos não anotados permanecem 255 (desconhecidos) e allowed=0. O novo treinador e o grafo de oito especialistas continuam pendentes. Não iniciar treino apenas por existir uma proposta.

## Limitações

A primeira versão fornece ferramentas locais de inspeção e edição, não detecção automática de pirâmides ou colunas de Bertin. As anotações assistidas precisam de avaliação especializada independente. Os testes de regressão são publicados para execução local; validar a experiência do navegador antes de expandir o piloto.


## Atlas visual registrado (integração inicial)

A Curadoria Web aceita uma referência raster PNG/JPEG de até 8 MB, com título, origem, versão e licença declarada. O arquivo original e seu SHA-256, junto de uma prévia PNG normalizada para manter as coordenadas visuais estáveis, ficam em annotations/independent_anatomy/<sessão>/atlas/; o registro de cada caso é salvo em atlas/registrations/. A substituição exige confirmação na interface. Os metadados de licença são declarados pelo pesquisador e não constituem verificação jurídica.

Para alinhar, escolha ao menos três papéis anatômicos distintos entre contorno, polos e hilo/CEC. Marque cada ponto uma vez na referência e uma vez no ultrassom. O editor calcula uma transformação afim, permite ajustar escala, rotação, deslocamento e opacidade e salva a transformação com hashes das duas fontes. O ultrassom não é reamostrado nem alterado; a projeção é desenhada apenas como camada visual. As máscaras, os rascunhos e as revisões humanas continuam em seus próprios arquivos.

Este incremento não inclui atlas vetorial, deformação TPS, auditoria completa de continuidade R1–R7, nem validação clínica. Correspondências colineares são rejeitadas; extrapolação e distorção fora dos limites ainda precisam de auditoria visual humana. Trate o atlas como orientação para a anotação, nunca como ground truth ou rótulo treinável.
