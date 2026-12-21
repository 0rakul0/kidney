# Limpeza conservadora de `results`

O script `scripts/limpar_results.py` usa apenas a biblioteca padrão do Python. Execute na raiz do projeto, com todos os treinamentos e processos que acessam `results` encerrados. O modo padrão é somente diagnóstico: não apaga arquivos.

## PowerShell

```powershell
git pull --ff-only origin main
.venv\Scripts\python.exe scripts/limpar_results.py
.venv\Scripts\python.exe scripts/limpar_results.py --visuais --listar
```

Para aplicar apenas a limpeza padrão, de checkpoints de retomada de G6/G6b comprovadamente concluídos:

```powershell
.venv\Scripts\python.exe scripts/limpar_results.py --aplicar
```

Para incluir imagens de `previews/` e `edits/`, após preservar exemplos usados na dissertação:

```powershell
.venv\Scripts\python.exe scripts/limpar_results.py --visuais --aplicar
```

É necessário digitar `LIMPAR` para confirmar. O plano é verificado novamente antes de executar. A exclusão é permanente (não usa a lixeira). Se algum erro ocorrer durante a aplicação, os arquivos já processados podem ter sido removidos; não há rollback global.

## Arquivamento opcional

Pesos de épocas antigas podem ser dependências de relatórios. Eles não são apagados por padrão. Em um volume externo com espaço suficiente:

```powershell
.venv\Scripts\python.exe scripts/limpar_results.py --arquivar-epocas "E:\kidney_archive" --listar
.venv\Scripts\python.exe scripts/limpar_results.py --arquivar-epocas "E:\kidney_archive" --aplicar
```

O destino é um exemplo: substitua pelo caminho real de outro volume. Cada arquivo de época selecionado é copiado preservando seu caminho relativo a `results`, verificado por SHA-256 e só então removido da origem. Um backup existente com conteúdo diferente interrompe a operação. Relatórios que exigem pesos de todas as épocas poderão precisar da restauração dos arquivos aos caminhos originais. Não publique backups de dados clínicos em repositórios públicos.

## Proteções e escopo

- Inventário por tamanho lógico dos arquivos (não necessariamente o espaço físico recuperado pelo sistema de arquivos).
- Limpeza padrão restrita a `resume.pth` de execuções reconhecidas e concluídas em `family_g_04` e `family_g_05`; exige os marcadores de conclusão, métricas, protocolos, históricos e hashes dos pesos finais pertinentes.
- A opção `--visuais` abrange apenas imagens de pastas de visualização de execuções verificadas nos grupos reconhecidos. Não elimina máscaras.
- O arquivamento seleciona apenas `epoch_*.pth` de execuções concluídas reconhecidas; mantém os melhores pesos no lugar.
- Preserva arquivos desconhecidos, experimentos incompletos, melhores modelos, pesos finais, máscaras, métricas, protocolos, atlas, caches de professores e dados da cápsula. Não remove diretórios inteiros.
- Não segue links simbólicos nem junctions; evita selecionar arquivos com múltiplos hardlinks. O script não é um gerenciador de concorrência: não execute junto de treinos.
- A opção `--results` permite indicar outra pasta real chamada `results` para diagnóstico ou limpeza.

## Testes

```powershell
.venv\Scripts\python.exe -m pytest tests/test_limpar_results.py -v
```

Os testes utilizam arquivos simulados em diretórios temporários, incluindo corrupção de hashes, backups conflitantes, alterações depois do planejamento, proteção de máscaras e confirmação manual. Não acessam resultados clínicos reais. A validação inicial foi feita em Linux; execute primeiro a simulação no Windows.
