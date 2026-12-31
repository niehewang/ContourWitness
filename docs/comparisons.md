# Comparing fingerprint readouts

The benchmark assumes local access to each reference network and only a binary mask from each candidate. Each submitted image consumes one query. A trajectory of five images costs five queries. The probe bank is constructed once per reference and reused across candidates. Methods use different reference information and may query different images.

| Method | Binary segmentation adaptation | Reference |
| --- | --- | --- |
| AKH | Agreement on final masks for sampled natural inputs. The anchor-only alternative reads the selected location. | [Godinot et al.](https://doi.org/10.1609/aaai.v39i16.33848) |
| SAC-JC | Compare pairwise sample relationships derived from dense predictions. The alternative uses foreground cosine similarity. | [Guan et al.](https://doi.org/10.1007/s11263-024-02254-w) |
| ABF | Select boundary anchors using source features and margins, then compare the predictions for the perturbed inputs. | [Yu et al.](https://doi.org/10.3390/electronics15143063) |
| ADV-TRA | Compare binary predictions along source-generated trajectories, keeping whole trajectories together at each query budget. | [Xu et al.](https://doi.org/10.52202/079017-2213) |

These are adaptations to a common hard-mask interface. The papers above describe the original tasks. The code in `baselines.py` defines probe construction, `ext_eval.py` implements the direct readouts and `ext_fast.py` evaluates repeated comparisons. `swap.py` measures how changing the readout on a fixed probe set affects rankings.

## Reading the comparison arrays

The primary policy indices 1–4 represent dilation by two pixels, erosion by two pixels, six epochs of adaptation, and that adaptation followed by dilation. Index 0 denotes the native network. The first four U-Net roots per domain serve as references, the next four as calibration models and the final eight as independent comparison models. For each of the other architectures, two references are compared with four independent models per domain without a calibration split. A tie counts as half a win. The bootstrap resamples model identities within each domain and retains repeated outcomes for each selected model.

The first ten probes in each domain define the primary comparison. The four domains are Kvasir-SEG, BUS-BRA, FIVES and ISIC 2018, in that order. In the comparison of morphological representatives, the first two domains informed development and the last two were held out. `new` refers to the last two domains, `old` to the development pair and `pooled` to all four. The separate BUSI images probe transfer from BUS-BRA. Nonmedical ImageNetV2 images measure contour support and ranking outside the training domains.

A high score alone cannot establish a common origin. Compare related models with independent controls and inspect the loss of task quality. In particular, closing can make a mask compatible with an erosion that was never applied. The additional policy tests include that failure case.
