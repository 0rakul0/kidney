# Contribuições, evidências e referências — AC-MoE renal

Atualização: 22/12/2026. Escopo: o projeto já realizado, não revisão
sistemática exaustiva nem prova de precedência mundial. Nome AC-MoE
(Anatomical Cooperative Mixture of Experts) provisório.

## Pergunta e objetivo

Desenvolver e avaliar uma abordagem anatômica cooperativa para
segmentação e caracterização quantitativa do córtex renal em imagens
2D de ultrassonografia. Investigar descritores de intensidade e textura
potencialmente relacionados a alterações renais; sem diagnóstico de
fibrose na ausência de referência clínica/histopatológica apropriada.
A forma estimada 3D é uma extensão opcional, não o objetivo principal.

## Fontes de dados e evidência

| Fonte | Uso efetivo / limite |
|---|---|
| [KidneyUS](https://github.com/rsingla92/kidneyUS), [artigo Singla et al.](https://doi.org/10.1007/978-3-031-44521-7_15) | Base supervisionada 2D; máscaras anatômicas e comparação de leitores. Protocolo intrarrenal atual: 234 treino, 50 validação, 51 teste reservado (diferente de protocolos históricos). |
| [Clinical Ultrasound Image Repository](https://registry.opendata.aws/clinical-ultrasound-image-data/) | Ampliação externa, candidatos a pseudo-rótulos, curadoria; não são automaticamente ground truth nem validação clínica. |
| [TRUSTED, artigo](https://doi.org/10.1038/s41597-025-04467-1), [dados v1](https://doi.org/10.6084/m9.figshare.27981050.v1), [IRCAD](https://www.ircad.fr/research-and-development/dataset-trusted/), [código dos autores](https://github.com/IRCAD/trusted_code_nsd) | 59 volumes US de 39 pacientes, máscaras externas de consenso. R4b/R4c: 35/12/12 rins, folds oficiais por paciente. Seguir termo de uso. Não rótulos intrarrenais/fibrose. |
| NIDUS, Karim, bases Kaggle de Kaur/Bnouiri e CGPxy | Fontes prospectadas no artigo/engenharia; não afirmar inclusão nos experimentos G/H sem manifesto. |
| Hansen, O'Neill, Hatch, Wikimedia, NephroPOCUS | Anatomia e exemplos de imagem; distinguir revisão por pares de material educativo/figura. |
| [Artigo SBBD original](https://doi.org/10.5753/sbbd.2026.249511), versão histórica em artigo/SBBD_2026___Jefferson | Trabalho anterior do projeto. Preservar como ponto de partida, não duplicar como nova contribuição. |
| Repositório Kidney, docs/experimentos e manifestos locais | Código, controle de versões, resultados por protocolo, testes e ablações. Dados e pesos não são publicáveis por padrão. |

## O que herdamos e o que desenvolvemos

| Etapa | Base da literatura / chave BibTeX | Adaptação própria e evidência necessária |
|---|---|---|
| Segmentação inicial | Ronneberger2015; Zhou2018UNetPP; Chen2017DeepLabV3; Chen2018DeepLab; Xie2021SegFormer; He2016ResNet | Comparações locais, cascata de cápsula para ROI nativa. DeepLabV3 e V3+ são métodos distintos; citar o efetivamente usado. |
| Pré-processamento | Zuiderveld1994CLAHE | Entrada do modelo pode usar CLAHE; medidas usam cinza original. |
| Pseudo-rótulos/curadoria | Lee2013PseudoLabel; Budd2021HITL; Jiao2024SSLReview; Su2024ReliablePseudo; DiazPinto2024MONAILabel; Ma2024MedSAM; CVATDocumentation; OHIFDocumentation | Fluxo renal específico por camada, consenso como triagem, aceitação/correção/rejeição por leitor, histórico e ROI de ecogenicidade; não inventamos human-in-the-loop. Medir custo, concordância e qualidade frente a controles. |
| Destilação e multiescala | Hinton2015Distillation; Qin2021MedicalKD; Shu2021ChannelKD; Chen2026MKNet | Pais U-Net e DeepLabV3; experimentos nativos; ConvNeXt 256/384, Swin 512 e CNN nativa com alinhamento espacial. |
| Especialistas/atenção | Jacobs1991MoE; Shazeer2017MoE; Vaswani2017Attention; Liu2022ConvNeXt; Liu2021Swin; Zuo2025RenalAttention | Especialistas com semântica explícita córtex, medula, CEC, interfaces (auxiliar, não tecido). Roteamento espacial; todos os quatro são computados, não alegar MoE esparso. |
| Atlas anatômico | Wang2013MultiAtlas; Farneback2003 | Doadores treino-only e exclusão de exame/fold; registro afim, similaridade forma/textura, deformação limitada; prior nos logits. Não é a implementação do joint label fusion original. |
| Memória e cooperação | MoE/atenção e multi-atlas acima | G6c–G6g: memória compartilhada, atenção local/global entre pares sem autoconsulta, resíduos limitados e inicialização nula, contexto contínuo individual vs média vs zero. Hipótese original de integração; benefício G6g ainda não demonstrado. |
| Avaliação | Dice1945; Jaccard1901; Jaccard1912; Taha2015Metrics; Salehi2017Tversky; Lin2017Focal; Kervadec2021Boundary; Loshchilov2019AdamW | Partições por exame, predição de cápsula OOF no treino, leitores A1/A2, votos suaves, sementes pareadas, bootstrap por exame; perdas e controles documentados. |
| Ecogenicidade | Manley2001; Moghazi2005; Araujo2020; Beutler2024SRI; Zhao2025Echogenicity; Athavale2021; Chen2023; Ge2022; Qin2024Fibrosis | Medidas locais córtex/CEC pareadas por profundidade aproximada, ROIs revisáveis; H1a quantifica efeito de máscaras na intensidade/textura em comparação com discordância humana. Sem rótulo histológico suficiente, não afirmar detecção de fibrose. |
| Radiômica | Haralick1973; Zwanenburg2020IBSI; BlandAltman1986 | Descritores definidos, discretização fixa, sensibilidade à erosão e cobertura; não afirmar conformidade integral IBSI. |
| Forma 3D | Cootes1995ASM; Leventon2000Shape; Ndzimbong2025TRUSTED; TRUSTEDData2025; Warfield2004STAPLE | R4a/b taper paramétrico, R4c PCA de SDF com treino por paciente, simetria em profundidade, restrição do corte. Não reconstruir paciente a partir de uma imagem sem pose. R5a visualização complementar. |

### Trabalhos relacionados mais próximos

- Zuo, Li e Tian (2025), [Diagnostics](https://doi.org/10.3390/diagnostics15151978): segmentação de múltiplas estruturas renais com duas atenções. Logo, atenção e segmentação multiestrutura não são novidade isolada. Nosso diferencial a testar é a semântica explícita dos especialistas, guia anatômico recuperado sem vazamento e comunicação residual entre eles.
- Chen et al. (2026), [MK-Net](https://doi.org/10.1109/ISCAS66217.2026.11562078), [registro HKU](https://hub.hku.hk/handle/10722/375885): fusão semântica multiescala e destilação no KidneyUS. Não alegar que multiescala/destilação por si só seja inédita. Comparar conceitualmente e reproduzir no mesmo split antes de afirmar superioridade.
- Wang et al. (2013), [Multi-Atlas](https://doi.org/10.1109/TPAMI.2012.143): a fusão de atlas é conhecida; a contribuição proposta é usar priors e memória anatômica para modulação e troca de evidência entre especialistas renais.
- Budd et al. (2021), [human-in-the-loop](https://doi.org/10.1016/j.media.2021.102062), e MONAI Label/MedSAM: ferramentas de assistência existem; a contribuição aqui é curadoria renal integrada a protocolos quantitativos e rastreabilidade de revisão.
- Manley e O'Neill (2001), [quantificação cortical](https://doi.org/10.1016/S0272-6386(01)80118-9); Moghazi et al. (2005), [histologia](https://doi.org/10.1111/j.1523-1755.2005.00230.x); Athavale et al. (2021), [IFTA](https://doi.org/10.1001/jamanetworkopen.2021.11176). Quantificar intensidade e estudar histologia não é inédito. O projeto investiga se sua segmentação e curadoria permitem medir o córtex de modo reproduzível; não possui ainda validação equivalente com biópsia.

## Resultados e limites até aqui

- Baseline F8, 49 pares, média das 3 sementes: IoU cortical 41,876%, média das estruturas 54,853%. G3b-F8: 42,532% e 55,189%, respectivamente. O ganho cortical de Dice foi aproximadamente 0,848 p.p. Os controles G4 e refinamentos G5/G6/G6b não justificaram promoção automática. Ver [família G](../experimentos/familia_g/README.md), [G3b/G4](../experimentos/familia_g/G3b_G4.md), [G5/G6](../experimentos/familia_g/G5_G6.md), [G6b](../experimentos/familia_g/G6b.md).
- G6f.1: excentricidade e profundidade média do CEC tiveram redução relativa de MAE de 18,14% e 25,58% na validação frente ao prior. G6f.2 não melhorou substancialmente a segmentação. A classificação topológica discreta G6f não discriminou os grupos, em parte pela anotação cortical incompleta. Não transformar isso em anatomia obrigatória.
- G6g implementado, resultados reais não recebidos; G6h e nova validação final ainda pendentes. Não atribuir ao AC-MoE final métricas de variantes anteriores. Em G7, houve exposição qualitativa prévia a exemplo de teste da cápsula; a validação foi usada em escolhas. Novo teste independente necessário.
- R4c (usuário executou; hashes dos relatórios/modelo conferidos): Dice volumétrico central 92,474% vs 91,441% R4b; deslocados -9/+9 mm 68,791%/68,388%, com SSM_mean 71,062%/70,581%. Pose oracle e máscara de entrada verdadeira. Não inferir desempenho em KidneyUS real, nem comparar Dice 3D de rim inteiro com Dice 2D cortical. [Detalhes R4c](../experimentos/familia_r/R4c.md).
- H1a implementado; quatro testes sintéticos de descritores passaram, runner compilado, sem resultados reais ainda. [Protocolo H1a](../experimentos/familia_h/H1a.md).

## Caminho prioritário

G6g (controles pareados) → G6h (córtex: supervisão de desconhecidos,
comparação sem alterar teste) → avaliação congelada e coorte externa.
H1a roda em paralelo, sem precisar de G6g. H2/H3 estudam intensidade
relativa, textura e distribuição 2D, controle de aquisição e
reprodutibilidade. R4d suspenso; R5a opcional. Nenhuma etapa usa forma
3D estimada para preencher intensidade ou lesão fora do corte.
As hipóteses de associação com fibrose precisam de referência clínica
e histológica, sem confundir opacidade com diagnóstico.

## Bibliografia completa do artigo canônico

Arquivo editável: [sbc-template.bib](../../artigo/artigo_base/sbc-template.bib).
Foram preservadas as 69 entradas históricas e adicionadas 21
entradas metodológicas, além de três entradas recuperadas da versão
histórica SBBD (Jaccard1901, Lima2021DataLakeSaude e Constantino2022SBBD).
A tabela é um índice integral das 93
entradas dessa versão do BibTeX, não uma revisão sistemática. Os trabalhos
centrais novos e relacionados acima foram conferidos nas fontes indicadas.
As entradas legadas são preservadas conforme o artigo e requerem revisão
bibliográfica antes da submissão; algumas são bases de dados, documentação,
material visual ou preprints, não estudos revisados por pares. Não afirmar
que toda entrada do catálogo foi utilizada em um experimento.

| Chave | Ano | Título | Identificador |
|---|---:|---|---|
| Athavale2021 | 2021 | Development and Validation of a Deep Learning Model to Quantify Interstitial Fibrosis and Tubular Atrophy From Kidney Ultrasonography Images | [DOI](https://doi.org/10.1001/jamanetworkopen.2021.11176) |
| Chen2022Segmentation | 2022 | A novel convolutional neural network for kidney ultrasound images segmentation | [DOI](https://doi.org/10.1016/j.cmpb.2022.106712) |
| Chen2023 | 2023 | Ultrasound-based radiomics analysis in the assessment of renal fibrosis in patients with chronic kidney disease | [DOI](https://doi.org/10.1002/jum.16274) |
| Ge2022 | 2023 | Diagnostic accuracy of ultrasound-based multimodal radiomics modeling for fibrosis detection in chronic kidney disease | [DOI](https://doi.org/10.1007/s00330-022-09268-3) |
| Manley2001 | 2001 | How echogenic is echogenic? Quantitative acoustics of the renal cortex | [DOI](https://doi.org/10.1016/S0272-6386(01)80118-9) |
| Araujo2020 | 2020 | Sonographically determined kidney measurements are better able to predict histological changes and a low CKD-EPI eGFR when weighted towards cortical echogenicity | [DOI](https://doi.org/10.1186/s12882-020-01786-4) |
| Moghazi2005 | 2005 | Correlation of Renal Histopathology with Sonographic Findings | [DOI](https://doi.org/10.1111/j.1523-1755.2005.00230.x) |
| Chavhan2008 | 2008 | Renal pyramid echogenicity in ureteropelvic junction obstruction: correlation between altered echogenicity and differential renal function | [DOI](https://doi.org/10.1007/s00247-008-0912-1) |
| Ronneberger2015 | 2015 | U-Net: Convolutional Networks for Biomedical Image Segmentation | [DOI](https://doi.org/10.1007/978-3-319-24574-4_28) |
| Zhou2018UNetPP | 2018 | UNet++: A Nested U-Net Architecture for Medical Image Segmentation | [DOI](https://doi.org/10.1007/978-3-030-00889-5_1) |
| Chen2018DeepLab | 2018 | Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation | [DOI](https://doi.org/10.1007/978-3-030-01234-2_49) |
| Xie2021SegFormer | 2021 | SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers | [Fonte](https://proceedings.neurips.cc/paper_files/paper/2021/file/64f1f27bf1b4ec22924fd0acb550c235-Paper.pdf) |
| Singla2023KidneyUS | 2023 | The Open Kidney Ultrasound Data Set | [DOI](https://doi.org/10.1007/978-3-031-44521-7_15) |
| Shtaiyat2024KidneyOutlines | 2024 | Enhancing Kidney Outlines in 2D Ultrasound Images Using Deep Learning | [DOI](https://doi.org/10.26655/JMCHEMSCI.2024.7.4) |
| Lee2013PseudoLabel | 2013 | Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks | [Fonte](https://www.researchgate.net/publication/280581078_Pseudo-Label_The_Simple_and_Efficient_Semi-Supervised_Learning_Method_for_Deep_Neural_Networks) |
| Haralick1973 | 1973 | Textural Features for Image Classification | [DOI](https://doi.org/10.1109/TSMC.1973.4309314) |
| Breiman2001 | 2001 | Random Forests | [DOI](https://doi.org/10.1023/A:1010933404324) |
| Taha2015Metrics | 2015 | Metrics for Evaluating 3D Medical Image Segmentation: Analysis, Selection, and Tool | [DOI](https://doi.org/10.1186/s12880-015-0068-x) |
| MONAIClinicalUltrasound | 2026 | Clinical Ultrasound Image Repository | [Fonte](https://registry.opendata.aws/clinical-ultrasound-image-data/) |
| NIDUS2026 | 2026 | Ultrasound Open Access Datasets | [Fonte](https://ultrasound-open-access.nidusai.ca/) |
| Karim2025AbdominalUS | 2025 | Abdominal Ultrasound Image Dataset for Organ Classification and Disease Detection | [DOI](https://doi.org/10.54718/LZXF6315) |
| Ndzimbong2025TRUSTED | 2025 | TRUSTED: The Paired 3D Transabdominal Ultrasound and CT Human Data for Kidney Segmentation and Registration Research | [DOI](https://doi.org/10.1038/s41597-025-04467-1) |
| KaurKaggleKidneyStone | 2024 | Kidney Ultrasound Images Stone and No Stone | [Fonte](https://www.kaggle.com/datasets/gurjeetkaurmangat/kidney-ultrasound-images-stone-and-no-stone) |
| BnouiriKaggleRenalData | 2026 | Renal Data | [Fonte](https://www.kaggle.com/datasets/zaynebnouiri/renal-data) |
| CGPxyUltrasoundDataset | 2026 | Ultrasound-Dataset | [Fonte](https://github.com/CGPxy/Ultrasound-Dataset) |
| Hatch1996NormalRenalUltrasound | 1996 | Normal Renal Ultrasound | [Fonte](https://www.meddean.luc.edu/lumen/meded/urology/uskidnl.htm) |
| Hansen2016KidneyPictorialReview | 2016 | Ultrasonography of the Kidney: A Pictorial Review | [DOI](https://doi.org/10.3390/diagnostics6010002) |
| WikimediaNormalAdultKidney | 2015 | Normal Adult Kidney | [Fonte](https://commons.wikimedia.org/wiki/File:Normal_adult_kidney.jpg) |
| Koratala2019RenalCorticalEchogenicity | 2019 | Increased Renal Cortical Echogenicity Does Not Always Indicate Chronic Kidney Disease | [Fonte](https://nephropocus.com/2019/06/02/increased-renal-cortical-echogenicity-does-not-always-indicate-chronic-kidney-disease/) |
| ONeill2014RenalRelevantRadiology | 2014 | Renal Relevant Radiology: Use of Ultrasound in Kidney Disease and Nephrology Procedures | [DOI](https://doi.org/10.2215/CJN.03170313) |
| Khan2024KidneySeg | 2024 | Transformative Deep Neural Network Approaches in Kidney Ultrasound Segmentation: Empirical Validation with an Annotated Dataset | [DOI](https://doi.org/10.1007/s12539-024-00620-3) |
| Budd2021HITL | 2021 | A Survey on Active Learning and Human-in-the-Loop Deep Learning for Medical Image Analysis | [DOI](https://doi.org/10.1016/j.media.2021.102062) |
| Jiao2024SSLReview | 2024 | Learning with Limited Annotations: A Survey on Deep Semi-Supervised Learning for Medical Image Segmentation | [DOI](https://doi.org/10.1016/j.compbiomed.2023.107840) |
| Su2024ReliablePseudo | 2024 | Mutual Learning with Reliable Pseudo Label for Semi-Supervised Medical Image Segmentation | [DOI](https://doi.org/10.1016/j.media.2024.103111) |
| Huang2025SemiPLC | 2025 | SEMI-PLC: A Framework for Semi-Supervised Medical Images Segmentation with Pseudo Label Correction | [DOI](https://doi.org/10.1016/j.cmpb.2025.109027) |
| Tajbakhsh2020Imperfect | 2020 | Embracing Imperfect Datasets: A Review of Deep Learning Solutions for Medical Image Segmentation | [DOI](https://doi.org/10.1016/j.media.2020.101693) |
| Beutler2024SRI | 2024 | An Objective Computer-Assisted Measurement of Sonographic Renal Cortical Echogenicity: The Splenorenal Index | [DOI](https://doi.org/10.1097/RUQ.0000000000000646) |
| Zhao2025Echogenicity | 2025 | Quantifying Ultrasound Echogenicity Difference for Accurate Chronic Kidney Disease Diagnosis | [DOI](https://doi.org/10.1007/s40620-025-02352-z) |
| Qin2024Fibrosis | 2024 | Multimodal Ultrasound Deep Learning to Detect Fibrosis in Early Chronic Kidney Disease | [DOI](https://doi.org/10.1080/0886022X.2024.2417740) |
| Zuo2025RenalAttention | 2025 | A Segmentation Network with Two Distinct Attention Modules for the Segmentation of Multiple Renal Structures in Ultrasound Images | [DOI](https://doi.org/10.3390/diagnostics15151978) |
| DiazPinto2024MONAILabel | 2024 | MONAI Label: A Framework for AI-Assisted Interactive Labeling of 3D Medical Images | [DOI](https://doi.org/10.1016/j.media.2024.103207) |
| Ma2024MedSAM | 2024 | Segment Anything in Medical Images | [DOI](https://doi.org/10.1038/s41467-024-44824-z) |
| Aljabri2022AnnotationSurvey | 2022 | Towards a Better Understanding of Annotation Tools for Medical Imaging: A Survey | [DOI](https://doi.org/10.1007/s11042-022-12100-1) |
| CVATDocumentation | 2026 | CVAT: Computer Vision Annotation Tool Documentation | [Fonte](https://docs.cvat.ai/) |
| OHIFDocumentation | 2026 | OHIF Medical Imaging Viewer Documentation | [Fonte](https://docs.ohif.org/) |
| Chen2017DeepLabV3 | 2017 | Rethinking Atrous Convolution for Semantic Image Segmentation | [Fonte](https://arxiv.org/abs/1706.05587) |
| Wang2025KidneyNLP | 2025 | Natural language processing for kidney ultrasound analysis: correlating imaging reports with chronic kidney disease diagnosis | [DOI](https://doi.org/10.1080/0886022X.2025.2539938) |
| Zhang2026RenalUSDLReview | 2026 | Deep learning in renal ultrasound: applications, challenges, and future outlook | [DOI](https://doi.org/10.3389/fonc.2025.1730628) |
| Elhaie2026RenalUSMeta | 2026 | Diagnostic accuracy of AI-augmented renal ultrasound for degenerative kidney disorders: a systematic review and meta-analysis | [DOI](https://doi.org/10.1080/20565623.2026.2730711) |
| Busch2025RadiologyStructuredLLM | 2025 | Large language models for structured reporting in radiology: past, present, and future | [DOI](https://doi.org/10.1007/s00330-024-11107-6) |
| Reichenpfader2024RadiologyIE | 2024 | A scoping review of large language model based approaches for information extraction from radiology reports | [DOI](https://doi.org/10.1038/s41746-024-01219-0) |
| Artsi2025RadiologyLLMReview | 2025 | Large language models in radiology reporting - A systematic review of performance, limitations, and clinical implications | [DOI](https://doi.org/10.1016/j.ibmed.2025.100287) |
| Bluethgen2025RadiologyLLMBestPractices | 2025 | Best Practices for Large Language Models in Radiology | [DOI](https://doi.org/10.1148/radiol.240528) |
| Li2023LLaVAMed | 2023 | LLaVA-Med: Training a Large Language-and-Vision Assistant for Biomedicine in One Day | [DOI](https://doi.org/10.48550/arXiv.2306.00890) |
| Cui2024BioMedVITAL | 2024 | Biomedical Visual Instruction Tuning with Clinician Preference Alignment | [DOI](https://doi.org/10.48550/arXiv.2406.13173) |
| Sellergren2026MedGemma | 2026 | An open vision-language model for diverse medical applications | [DOI](https://doi.org/10.1038/s41591-026-04626-w) |
| Bai2025Qwen25VL | 2025 | Qwen2.5-VL Technical Report | [DOI](https://doi.org/10.48550/arXiv.2502.13923) |
| Araujo2026GlomerularUS | 2026 | Correlation Between Computer-Assisted Ultrasonographic Parameters and Histological Findings in Glomerular Diseases: A Multivariate Ordinal Analysis | [DOI](https://doi.org/10.1002/jcu.70297) |
| Hao2026UltraReporter | 2026 | UltraReporter for transforming spoken diagnostic cues into structured ultrasound reports with large language models | [DOI](https://doi.org/10.1038/s41598-026-41439-w) |
| Zhang2026ThyroidStructured | 2026 | A comparative study of large language models (ChatGPT/DeepSeek) in generating structured thyroid ultrasound reports | [DOI](https://doi.org/10.1038/s41598-026-55656-w) |
| Cheng2026BreastUSLLM | 2026 | Benchmarking Open-Source Large Language Models for Breast Ultrasound Report Processing: A Multicenter Study | [DOI](https://doi.org/10.3390/diagnostics16213502) |
| Chen2026ThyroidVLM | 2026 | Comparative Performance of Multimodal Large Language Models in Grayscale Ultrasound-Based Classification of Thyroid Nodules | [DOI](https://doi.org/10.1053/j.sult.2026.08.002) |
| Hinton2015Distillation | 2015 | Distilling the Knowledge in a Neural Network | [Fonte](https://arxiv.org/abs/1503.02531) |
| Qin2021MedicalKD | 2021 | Efficient Medical Image Segmentation Based on Knowledge Distillation | [DOI](https://doi.org/10.1109/TMI.2021.3098703) |
| Shu2021ChannelKD | 2021 | Channel-Wise Knowledge Distillation for Dense Prediction | [DOI](https://doi.org/10.1109/ICCV48922.2021.00526) |
| Zhao2023MSKD | 2023 | MSKD: Structured Knowledge Distillation for Efficient Medical Image Segmentation | [DOI](https://doi.org/10.1016/j.compbiomed.2023.107284) |
| Qi2024GKD | 2024 | Exploring Generalizable Distillation for Efficient Medical Image Segmentation | [DOI](https://doi.org/10.1109/JBHI.2024.3385098) |
| Chen2026MKNet | 2026 | MK-Net: A Multi-Scale Semantic Propagation and Base-Channel Distillation Network for Multi-Class Kidney Ultrasound Segmentation | [DOI](https://doi.org/10.1109/ISCAS66217.2026.11562078) |
| Anjos2026SBBD | 2026 | Um Pipeline de Vis\~ao Computacional para An\'alise de Achados Hiperecog\^enicos em Ultrassonografia Renal | [DOI](https://doi.org/10.5753/sbbd.2026.249511) |
| Jacobs1991MoE | 1991 | Adaptive Mixtures of Local Experts | [DOI](https://doi.org/10.1162/neco.1991.3.1.79) |
| Shazeer2017MoE | 2017 | Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer | [Fonte](https://arxiv.org/abs/1701.06538) |
| Vaswani2017Attention | 2017 | Attention Is All You Need | [Fonte](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) |
| Liu2022ConvNeXt | 2022 | A ConvNet for the 2020s | [DOI](https://doi.org/10.1109/CVPR52688.2022.01167) |
| Liu2021Swin | 2021 | Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows | [DOI](https://doi.org/10.1109/ICCV48922.2021.00986) |
| Wang2013MultiAtlas | 2013 | Multi-Atlas Segmentation with Joint Label Fusion | [DOI](https://doi.org/10.1109/TPAMI.2012.143) |
| Farneback2003 | 2003 | Two-Frame Motion Estimation Based on Polynomial Expansion | [Fonte](https://www.ida.liu.se/ext/WITAS-ev/Computer_Vision_Technologies/Papers/scia03_farneback.pdf) |
| Cootes1995ASM | 1995 | Active Shape Models -- Their Training and Application | [DOI](https://doi.org/10.1006/cviu.1995.1004) |
| Leventon2000Shape | 2000 | Statistical Shape Influence in Geodesic Active Contours | [Fonte](https://static.aminer.org/pdf/PDF/000/128/424/statistical_shape_influence_in_geodesic_active_contours.pdf) |
| Warfield2004STAPLE | 2004 | Simultaneous Truth and Performance Level Estimation (STAPLE): An Algorithm for the Validation of Image Segmentation | [DOI](https://doi.org/10.1109/TMI.2004.828354) |
| Dice1945 | 1945 | Measures of the Amount of Ecologic Association Between Species | [DOI](https://doi.org/10.2307/1932409) |
| Jaccard1912 | 1912 | The Distribution of the Flora in the Alpine Zone | [DOI](https://doi.org/10.1111/j.1469-8137.1912.tb05611.x) |
| Salehi2017Tversky | 2017 | Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks | [Fonte](https://arxiv.org/abs/1706.05721) |
| Zwanenburg2020IBSI | 2020 | The Image Biomarker Standardization Initiative: Standardized Quantitative Radiomics for High-Throughput Image-based Phenotyping | [DOI](https://doi.org/10.1148/radiol.2020191145) |
| BlandAltman1986 | 1986 | Statistical Methods for Assessing Agreement Between Two Methods of Clinical Measurement | [DOI](https://doi.org/10.1016/S0140-6736(86)90837-8) |
| TRUSTEDData2025 | 2025 | TRUSTED Dataset, Version 1 | [DOI](https://doi.org/10.6084/m9.figshare.27981050.v1) |
| He2016ResNet | 2016 | Deep Residual Learning for Image Recognition | [Fonte](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) |
| Zuiderveld1994CLAHE | 1994 | Contrast Limited Adaptive Histogram Equalization | [DOI](https://doi.org/10.1016/B978-0-12-336156-1.50061-6) |
| Loshchilov2019AdamW | 2019 | Decoupled Weight Decay Regularization | [Fonte](https://openreview.net/forum?id=Bkg6RiCqY7) |
| Lin2017Focal | 2017 | Focal Loss for Dense Object Detection | [Fonte](https://arxiv.org/abs/1708.02002) |
| Kervadec2021Boundary | 2021 | Boundary Loss for Highly Unbalanced Segmentation | [DOI](https://doi.org/10.1016/j.media.2020.101851) |
| Lima2021DataLakeSaude | 2021 | Uma proposta de data lake para pesquisa em saúde a partir de data pools multicêntricos interoperáveis | [Fonte histórica](https://sol.sbc.org.br/index.php/sbbd/article/view/17900) |
| Constantino2022SBBD | 2022 | Segmentação e Classificação Semântica de Trechos de Diários Oficiais Usando Aprendizado Ativo | [DOI](https://doi.org/10.5753/sbbd.2022.224656) |
| Jaccard1901 | 1901 | Étude comparative de la distribution florale dans une portion des Alpes et du Jura | [DOI](https://doi.org/10.5169/seals-266450) |

As duas referências SBBD de engenharia de dados/aprendizado ativo
foram recuperadas do artigo histórico; as páginas não puderam ser
reabertas nesta revisão. A referência de Jaccard de 1901 teve título
e DOI conferidos no arquivo da ETH. A versão histórica permanece intacta.

## Fontes de software / implementação

O código usa PyTorch/torchvision, timm, Transformers, OpenCV, NumPy,
SciPy, Nibabel, Plotly e scikit-image. Documentação:
[PyTorch](https://pytorch.org/docs/stable/),
[torchvision](https://docs.pytorch.org/vision/stable/),
[timm](https://huggingface.co/docs/timm/),
[Transformers](https://huggingface.co/docs/transformers/),
[OpenCV](https://docs.opencv.org/),
[NumPy](https://numpy.org/doc/),
[SciPy](https://docs.scipy.org/doc/scipy/),
[Nibabel](https://nipy.org/nibabel/),
[Plotly](https://plotly.com/python/),
[scikit-image](https://scikit-image.org/docs/stable/).
As versões de execução devem vir dos protocolos/ambiente, não da versão
atual da documentação.

## Atualização experimental — H1b

G6g e H1a foram executados pelo pesquisador, e os resultados
de desenvolvimento estão registrados em [G6g](../experimentos/familia_g/G6g.md)
e [H1a](../experimentos/familia_h/H1a.md). O benefício da memória
individual vs média ainda é incerto na métrica primária. A próxima
contribuição metodológica a testar é a análise pareada da propagação
do erro geométrico para o MAE de intensidade, textura e heterogeneidade,
com contabilidade de omissões e de pixels não anotados:
[H1b](../experimentos/familia_h/H1b.md). Não se confunde com validação
de fibrose; a biblioteca de referências existente permanece aplicável.

## Atualização H1b e G6h.1

O ganho geométrico da cooperação não produziu redução conclusiva
do erro de intensidade/P90 no H1b. A comparação espacial revelou
menor recall de pixels corticais claros em relação a ambos os leitores.
A contribuição em desenvolvimento passa a testar a supervisão
parcial: zero dentro da cápsula manual não equivale a negativo certo.
G6h.1 isola essa política em dois refinadores idênticos e H1c
reavalia as medidas quantitativas. Ver
[G6h.1](../experimentos/familia_g/G6h1.md). Não afirmar causalidade,
equivalência ou diagnóstico de fibrose. Sem novo teste acessado.

## Avanço G6h.2a / H2a

G6h.1 e H1c concluídos sem ganho final. A supervisão parcial sob
essa configuração não demonstrou benefício. Não apagar esse
resultado negativo. [G6h.2a](../experimentos/familia_g/G6h2a.md)
separa diagnóstico de seleção e aprendizado, sem novo treino.
[H2a](../experimentos/familia_h/H2a.md) testa razões internas e
pareamento por linha, mantendo a variabilidade entre anotadores
e a disponibilidade das medidas explícitas. A literatura
Manley2001, Beutler2024SRI, Moghazi2005 e
ONeill2014RenalRelevantRadiology já está na bibliografia.
O pareamento por linha é uma escolha experimental própria, não
uma técnica clínica validada. A contribuição pretendida é a
avaliação da propagação do erro de máscaras para medidas relativas
com suporte comparável. Resultados reais ainda pendentes.

## Avanço após G6h.2a e H2a

G6h.1 sem ganho confirmado pela seleção de época zero e
identidade pixel a pixel. Não reivindicar benefício da perda
parcial. H2a mostrou estimativas relativas com erros da ordem
da discrepância humana, sem equivalência, e baixa cobertura
de córtex/CEC pareado. Implementados [G6h.2b](../experimentos/familia_g/G6h2b.md),
[H2b](../experimentos/familia_h/H2b.md) e [H3a](../experimentos/familia_h/H3a.md).
São ensaios exploratórios próprios de recuperação seletiva,
pareamento limitado por geometria e avaliação regional 2D,
apoiados nos métodos e referências anteriores. Nenhuma alegação
de algoritmo universal inédito, eficácia clínica ou resultado
real antes de executar o dataset. A família R permanece extra.

## Atualização: G6h.3a, H3b e H4a

A recuperação interna G6h.2b não apresentou ganho conclusivo.
H2b e H3a forneceram resultados exploratórios de ecogenicidade
relativa e atributos regionais. O próximo desenho mantém
a cápsula como limite geométrico da cascata, comparando
expansão controlada por probabilidade e controle geométrico,
sem atribuir rótulos a novos pixels. H3b explicita regiões
omitidas e disponibilidade; H4a integra 41 descritores por
imagem/modelo/semente. São auditorias metodológicas do projeto,
não reivindicações de ineditismo ou validação clínica.
Não foi necessário alterar a bibliografia; preservam-se as
referências de segmentação, radiômica, quantificação de
ecogenicidade e concordância já registradas. Ver
[G6h.3a](../experimentos/familia_g/G6h3a.md),
[H3b](../experimentos/familia_h/H3b.md) e
[H4a](../experimentos/familia_h/H4a.md).
