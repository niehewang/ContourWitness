# ContourWitness

ContourWitness ranks possible sources of a medical image segmentation model using only its binary outputs on aligned queries. Dilation or erosion can lower ordinary region overlap even when two masks share a boundary pattern. The method asks how consistently the boundary normals support one signed displacement per image.

- **CW** averages normal-weighted agreement over the union of two narrow bands, maximizing over a common offset.
- **Q-CW** first tests which disk operations could generate every candidate mask. It compares representative shapes when the test selects an operation.

## Try it on a CPU

Use Python 3.10 or 3.11 in a fresh environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python src/match.py
python tests/test_match.py
```

The example generates ten pairs of synthetic shapes with radius-two dilation. Expect approximately 0.888 for Dice, 0.919 for CW and 0.986 for Q-CW. The signed radius is +2. The example uses no downloaded images or weights.

For your own masks, save two boolean NumPy arrays with matching shape `[N, H, W]`. Use the same image order, field of view and pixel grid. Each array contains masks from one model. Use one common output policy per candidate stack.

```bash
python src/match.py source.npy candidate.npy
```

The result reports image count, mean scores, the inferred signed radius and the count of pairs with valid boundary support. A positive radius selects dilation, a negative radius selects erosion and zero leaves the masks unchanged. Larger scores indicate a closer match. Compare multiple candidates using the same queries. Scores are not calibrated ownership probabilities.

## Reproduce the experiments

See [data, training and inference](docs/training.md) for the inputs, exact weight versions, seeds and CUDA commands. The [comparison guide](docs/comparisons.md) describes the four fingerprint adaptations, calibration and rankings. After generating all response banks in a single directory, use new output directories for these three steps.

```bash
python src/second.py responses results/comparisons --workers 10
python src/operations.py responses results/comparisons results/operations --workers 10
python src/diagnostics.py responses results/diagnostics.json
```

The first command writes per-architecture summaries in `primary/`, canonical and relative scores in `secondary.json`, and readout comparisons in `crossover.json`. The second evaluates additional postprocessing operations, including closing, in `combined.json`. This step uses Linux process forking. The last command computes ranking reversals, support counts and offset histograms. Set `CW_WORKERS` to control the CPU workers used during natural-mask measurement.

| Directory | Contents |
| --- | --- |
| [src](src) | Data readers, segmentation networks, probe generation, signed distance fields, morphological operators and statistical comparisons |
| [tests](tests) | Analytic cases, reference calculations, synthetic archives and model tests |
| [scripts](scripts) | Source and history checks |
| [docs](docs) | Dataset access and reproduction protocols |

## Scope

Independent models can return similar masks. Dilation can erase fine vessels and make their source easier to match even as segmentation quality falls. An inferred operation describes compatibility with the masks, not necessarily what the service applied. Assess task quality, independent-model errors and the effect of alternative processing policies alongside ranking accuracy.

Synthetic tests exercise scoring and pipeline interfaces. The full experiment requires separate acquisition of the datasets and pretrained weights, substantial GPU computation, and local storage for model states and predictions. Training can vary across hardware and library builds. Keep all images, response banks and weights outside version control. Follow each provider's terms and applicable data-use requirements.

## Citation and terms

Cite the software using [CITATION.cff](CITATION.cff) and the commit you used. No software license has been granted for this repository. Contact the authors for permission to reuse or redistribute the code. Third-party datasets, models and packages remain subject to their own terms. See [SECURITY.md](SECURITY.md) for reporting guidance.
