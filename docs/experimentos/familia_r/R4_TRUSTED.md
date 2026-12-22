# R4a/R4b — TRUSTED e estimação de forma por um corte

## Fonte e acesso

TRUSTED, Ndzimbong et al., Scientific Data 12:615 (2025).
https://doi.org/10.1038/s41597-025-04467-1
Registro dos dados: https://doi.org/10.6084/m9.figshare.27981050.v1
Instituto: https://www.ircad.fr/research-and-development/dataset-trusted/
A página do IRCAD informa 48 pacientes com CT (96 rins), 59 volumes
3D US de 39 pacientes. As máscaras são do rim inteiro, não dos tecidos
intrarrenais nem de fibrose. Os autores solicitam o Data Usage Agreement
assinado e enviado antes de baixar os dados. Solicitar o termo e seguir
as instruções oficiais; o script não assina, envia ou contorna acesso.

## Executar no Windows, a partir da raiz do kidney

    .venv\Scripts\python.exe -m pip install requests numpy scipy nibabel plotly scikit-image pytest
    .venv\Scripts\python.exe -m pytest tests/test_trusted_r4.py -v
    .venv\Scripts\python.exe scripts/baixar_trusted.py

Após cumprir o termo, digitar AUTORIZADO no prompt. O script consulta os
metadados da versão 1 no Figshare, baixa o ZIP inteiro (cerca de 14,89
GiB), reaproveita o .part com HTTP Range quando suportado, confere o
MD5 publicado e o tamanho e extrai apenas volumes US e máscaras STAPLE.
A extração verifica CRC, impede caminhos inseguros e evita duplicação.
Reservar espaço para o ZIP e a extração seletiva (verificação de disco
no script); 30 GB livres é uma margem inicial, não um tamanho garantido.
Se o servidor ignorar Range, o download reinicia sem anexar bytes errados.
Se o arquivo parcial falhar na verificação, preservar/renomear antes de
nova tentativa. Se a API mudar ou o acesso for negado, consultar a fonte
oficial, não trocar para espelhos sem autorização.

Se já tiver o ZIP oficial obtido conforme o termo:

    .venv\Scripts\python.exe scripts/baixar_trusted.py --archive "D:\Downloads\TRUSTED_dataset_for_nsd.zip"

Com metadados disponíveis, o ZIP local deve corresponder à versão oficial.
Quando indisponíveis, só há verificação de CRC dos membros selecionados
(e SHA-256 local do arquivo); isso não autentica a origem. O manifesto
indica publisher_verified=false. Não enviar dados médicos ao GitHub.

Saídas locais em dataset_aumentado/trusted/ (já ignorado pelo Git):
archives/, data/US_images/, data/US_masks/GT_estimated_masksUS/,
download_manifest.json. O ZIP permanece intacto.

## R4b: auditoria e prior de forma

    .venv\Scripts\python.exe -m src.reconstruction.prepare_trusted

Confere os 59 pares por identificador anônimo e lateralidade, dimensões,
afine e unidades. Se o cabeçalho não tiver unidade, assume mm conforme
as especificações do dataset e registra a hipótese. As divisões US
oficiais constam em IRCAD/trusted_code_nsd/configs/anaconfig.yml.
Folds 1–3: treino (24 pacientes); fold 4: validação (7); fold 5:
reservado (8), apenas cabeçalhos, sem leitura de voxels. Os dois rins
de um paciente permanecem no mesmo conjunto. O código falha se a
estrutura, nomes, contagem ou divisões diferirem; não tenta adivinhar.

As dimensões físicas do rim são estimadas por PCA dos voxels de
primeiro plano. A implementação revisada processa as máscaras em
blocos de até 1 milhão de voxels e calcula momentos e extensões
projetadas a partir de todos os voxels nativos, sem subamostragem.
Máscaras .nii.gz são descompactadas temporariamente, uma por vez,
no disco de results/family_r_03/; o arquivo temporário é removido
ao sair do processamento normal ou por exceção. É necessário
espaço livre para uma máscara descompactada; o código verifica a
disponibilidade antes de iniciar. As máscaras originais não mudam.
Somente a grade canônica da validação é mantida em memória após a
leitura da máscara. A limitação anterior de 300 milhões de voxels
por volume e de 8 milhões de voxels de primeiro plano foi removida
em favor da leitura limitada por bloco. O inventário e o relatório
registram a nova metodologia; os resultados podem diferir da versão
amostrada anterior.
O prior inicial é a razão entre extensão do eixo menor e do eixo
maior. Calcula-se a mediana por paciente de treino, excluindo máscaras
que tocam as bordas (possível truncamento). P10/P50/P90 são quantis
empíricos de treino, não intervalos de confiança individuais.
A P50 é usada para estimar profundidade no R4a; o prior ainda não
é um modelo estatístico de forma completo nem uma rede neural.

A validação compara a razão fixa ilustrativa 0,45 com P50 do treino,
a partir de um único corte central no plano PCA de maior/intermediária
extensão extraído de cada máscara 3D de validação. O alinhamento e
centro são obtidos do volume de referência (condição controlada
oracle); apenas o corte entra no estimador. A grade é 129³, 1,5 mm,
e a avaliação usa Dice/IoU em todo o volume comum, não apenas no corte.
Não é uma validação de pose desconhecida de um exame 2D independente.
Não acessar os voxels do fold 5 nesta etapa. Uma futura avaliação
independente precisará controlar a seleção de plano e o domínio do
KidneyUS. Saídas: results/family_r_03/inventory.csv,
shape_prior.json, validation.csv e summary.json.

## R4a: estimador paramétrico de visão única

    .venv\Scripts\python.exe -m src.reconstruction.r4a_single
    Start-Process .\results\family_r_03\demo\viewer.html

Sem entrada, usa uma elipse sintética e o prior de treino se disponível;
caso contrário, usa razão meramente ilustrativa 0,45. A máscara central
é preservada exatamente. Um taper elipsoidal estima a superfície externa
fora do plano. A geometria fora do corte é uma hipótese simétrica e
não uma reconstrução anatômica do paciente. Pode-se rotacionar a malha
translúcida e visualizar a localização do corte. Não há preenchimento
artificial da intensidade, do córtex, da medula ou do CEC fora do corte.

Para usar uma imagem local e máscara já alinhadas, criar um NPZ com
`capsule` (2D, 0/1 ou 0/255), opcional `image` (2D, intensidade
original; sem CLAHE), `labels` (2D 0 fundo/desconhecido, 1 córtex,
2 medula, 3 CEC, 255 desconhecido), `spacing_mm_yx` (dy,dx se realmente
conhecidos). Sem espaçamento, as unidades são pixels e não milímetros.
Zero dentro da cápsula é tratado como desconhecido. Exemplo:

    .venv\Scripts\python.exe -m src.reconstruction.r4a_single --input dataset_aumentado/reconstruction/r4a_input.npz

Gera estimate.npz, estimate.json e viewer.html em single_view/.
O HTML contém a geometria e as intensidades disponíveis: manter local,
sem publicar dados clínicos. O AC-MoE não é executado por este script;
a conexão com a inferência automática será feita depois de validar o
prior e a procedência das máscaras. A etapa de visualização não foi
verificada em navegador; a geração de HTML foi testada.

## Verificação e resultados a compartilhar

Seis testes de CPU passaram (HTTP simulado, checksum, extração,
preservação da seção observada e agrupamento/ajuste geométrico). O
protótipo R4a gerou HTML e NPZ de um exemplo sintético. Não houve
acesso aos dados reais: o ambiente de desenvolvimento não resolve
api.figshare.com, e o termo precisa ser cumprido pelo pesquisador.
A leitura NIfTI e o download oficial ainda precisam ser verificados
no ambiente com acesso autorizado. Enviar inicialmente somente
summary.json, shape_prior.json, validation.csv e o log de eventuais
erros; não enviar ZIP, volumes ou identificação de pacientes.

### Testes da leitura em blocos

    .venv\Scripts\python.exe -m pytest tests/test_trusted_blocks.py tests/test_trusted_r4.py -v

Os cinco novos testes com máscaras sintéticas/proxies verificam os
momentos e extensões nativos, a reamostragem equivalente ao SciPy,
a rejeição de rótulos inválidos, a reserva dos voxels de teste e a
limpeza da descompressão temporária. Os testes locais não utilizaram
os arquivos TRUSTED reais nem a biblioteca NIfTI real (o ambiente
de teste utilizou um proxy simulado). Executar novamente a preparação
na máquina com os dados; não é necessário repetir o download.

### Decodificação de máscaras de consenso (R4b)

O código de referência dos autores (IRCAD/trusted_code_nsd,
src/trusted_datapaper_ds/dataprocessing/data.py, funções fuse_masks e
resiz_nparray) utiliza STAPLE, MaxFlow e reamostragem trilinear com
limiar de binarização 0,5. A política revisada aceita valores
normalizados entre 0 e 1 (inclusive fracionários), com tolerância
numérica de 1e-5 nos extremos, e mantém compatibilidade com a
codificação 255 de foreground (tolerância 1e-3). A regra é >=0,5.
Não são aceitos outros rótulos, valores não finitos nem escalas
arbitrárias. Não há normalização pelo máximo de cada bloco.

A mesma regra é aplicada às duas passagens de geometria e à
reamostragem canônica. O inventário registra mínimo, máximo,
contagens de valores intermediários e não exatamente binários,
foreground 255, dtype armazenado, slope/intercept NIfTI e política
de limiar. Valores intermediários não são automaticamente
interpretados como probabilidades calibradas. Os originais
permanecem intactos. O fold reservado continua sendo lido apenas
pelo cabeçalho. Se houver outro erro de rótulo, o log informa
arquivo, bloco, faixa, tipo e exemplos quando aplicável.

O teste do 206L real ainda depende da execução local. O relato
original não contém seus valores; a revisão corrige a suposição
de igualdade exata, sem pressupor que a máscara seja válida.
