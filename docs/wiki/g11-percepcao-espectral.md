# G11 — Percepção espectral experimental (01/01/2027)

G10 já designa anotação independente e supervisão parcial. G11 reserva esta frente.

## Integração inicial
FFT 2D, inversão regularizada de Wiener com PSF gaussiana hipotética (sigma em pixels de exibição), K constante com normalização DC. Não é deconvolução cega, nem recuperação garantida de detalhe perdido. PSF real depende da aquisição e profundidade. B-mode JPEG/PNG não é sinal RF. Podem aparecer halos e falsas interfaces.
- Curadoria principal e anatomia independente: sliders de mistura (0–100%), sigma (0,3–3 px) e K (log 0,001–0,2); desativação; debounce 180 ms. Visualização auxiliar independente sincronizada; na tela principal Wiener é exclusivo de CLAHE/super-res.
- Preservar imagem fonte, dimensões, coordenadas, anotações e métricas de ecogenicidade. Confirmar estruturas no original; manter incerteza.
- G11 PyTorch CPU/CUDA: quatro canais auxiliares (Wiener, baixa, média e alta frequência), opt-in no G7WideFamily(base,width=96,channels=20), com 9/16 inalterados. Adaptador legado somente para comparação histórica, não para nova supervisão independente.

## Experimentos propostos
G11a controle; G11b Wiener; G11c Fourier; G11d wavelets; G11e combinação; G11f roteamento espectral adaptativo. Treinador independente e ablações ainda pendentes. Usar anotações próprias aprovadas e mesmas divisões por exame, seeds 42/123/2026, sem ajuste no teste. Comparar Dice, IoU, HD95, estabilidade de contorno e artefatos. Ecogenicidade apenas no original, considerando aquisição. Sem resultados de treinamento ou validação clínica.

## Referências verificadas
1. Michailovich, O.; Tannenbaum, A. Despeckling of Medical Ultrasound Images. IEEE Trans Ultrason Ferroelectr Freq Control, 53(1), 64–78, 2006. [DOI 10.1109/TUFFC.2006.1588392](https://doi.org/10.1109/TUFFC.2006.1588392). [Texto](https://pmc.ncbi.nlm.nih.gov/articles/PMC3639001/).
2. Michailovich, O.; Tannenbaum, A. Blind Deconvolution of Medical Ultrasound Images: A Parametric Inverse Filtering Approach. IEEE Trans Image Process, 16(12), 3005–3019, 2007. [DOI 10.1109/TIP.2007.910179](https://doi.org/10.1109/TIP.2007.910179). [Texto](https://pmc.ncbi.nlm.nih.gov/articles/PMC3643020/).
3. Cloutier, G.; Destrempes, F.; Yu, F.; Tang, A. Quantitative ultrasound imaging of soft biological tissues: a primer for radiologists and medical physicists. Insights Imaging, 12, 127, 2021. [DOI 10.1186/s13244-021-01071-w](https://doi.org/10.1186/s13244-021-01071-w). [Texto](https://pmc.ncbi.nlm.nih.gov/articles/PMC8429541/).

Inspiração didática (não referência científica): [Reel leandrohirt.oficial](https://www.instagram.com/reel/DhqVKJBB-4E/), borramento horizontal artificial e filtro regularizado.
