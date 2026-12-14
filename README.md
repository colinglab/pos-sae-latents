# Parts-of-Speech as Emergent Categories in SAE Latent Space

Code for the EMNLP 2026 paper *"Parts-of-Speech as Emergent Categories in SAE Latent
Space"* (Bondielli, Passaro, Auriemma, Lenci). We study whether part-of-speech
(PoS) categories are encoded by individual Sparse Autoencoder (SAE) latents or
by structured groups of latents, using LLaMA-3-8B activations on the UD
English GUM treebank encoded with the `EleutherAI/sae-llama-3-8b-32x` SAE.

The pipeline follows the paper's three research questions:

- **RQ1 - Recoverability**: are PoS distinctions linearly recoverable from SAE
  activations? (one-vs-rest probing classifiers)
- **RQ2 - Organization**: how is that information organized in latent space?
  (feature salience, coverage/compactness, compact-feature multiclass
  classification)
- **RQ3 - Stability**: do the selected latent groups remain stable and
  systematic on held-out data?

## Repository structure

```
src/
  extraction/              Token-level SAE latent extraction from the GUM treebank
    extract_latents.py           SAE latent activations (main pipeline input)
    extract_dense_activations.py Raw dense/static hidden states (Table 2 baselines)

  probing/                 Core probing pipeline (RQ1-RQ3)
    probe_onevsrest.py            RQ1: one-vs-rest binary probes per PoS (Fig. 2, 3)
    probe_multiclass_cv.py        RQ2: compact-feature multiclass probe, CV (Fig. 5, 12; Table 7)
    probe_multiclass_train_test.py RQ3: same, trained on train / evaluated on held-out test

  coverage_and_results/    Salience, coverage, and results analysis (RQ2/RQ3)
    coverage_analysis.py            Feature salience + coverage/compactness (Fig. 4, 13; Table 6);
                                     produces the important_act_per_pos_layer{N}.pkl (L*) files
                                     consumed by probe_multiclass_cv.py / probe_multiclass_train_test.py
    multiclass_results_analysis.py  Coefficient heatmap + confusion matrix + LaTeX report
                                     from a probe_multiclass_* results.pkl (Fig. 5, 12; Table 7)
    coactivation_analysis.py        RQ3 held-out co-activation matrix + distinctiveness D(c)
                                     (Fig. 6; Table 8)

  controls_and_baselines/  Controls and baselines (Section 4.4/5.4)
    probe_bucket_eval.py                    Shared bucketed-evaluation helpers (ambiguous/OOV/open-closed)
    control_task_cv.py / control_task_train_test.py
                                             Hewitt & Liang (2019) control task: lexical-identity confound
    probe_dense_train_test.py               Dense (layer 30) / static-embedding (layer 0) baselines (Table 2)
    majority_baseline_train_test.py         Per-word-type majority/lexicon baseline
    compare_baselines.py                    Combines SAE/dense/static/majority into one bucketed table
    probe_multiclass_random_cv.py / probe_multiclass_random_train_test.py
                                             Random-latent-subset baseline at controlled overlap % (Table 3)
    aggregate_random_overlap_results.py     Summarizes the overlap sweep above

  robustness/              Supplementary hyperparameter-sensitivity sweeps (not a main-paper table)
    probe_multiclass_torch.py / probe_multiclass_train_test_torch.py
                                             GPU-accelerated (PyTorch FISTA) re-implementation of the
                                             compact-feature probe, for sweeping C x coverage threshold
    aggregate_sweep_results.py              Collects the above sweep runs into summary.csv
    probe_onevsrest_torch.py                Same idea, one-vs-rest per PoS instead of one multinomial
                                             classifier: binary FISTA probe per PoS restricted to an
                                             L* important-latent set, for sweeping C x coverage threshold
    aggregate_onevsrest_sweep_results.py    Collects the one-vs-rest sweep into a long-format table plus
                                             a PoS x C pivot per coverage-threshold file

  visualization/
    visualize_probing.py                    Per-layer summary/top-latent/UMAP plots from probe_onevsrest.py results
    visualize_probing_multilayer.py         Cross-layer F1 plot by PoS class (Appendix Fig. 8)

  controlled_dataset/      Controlled template dataset (Section 3.1/5.3; Table 1; Fig. 7, 15-18)
    extract_controlled_latents.py           Stanza-parse the templates + extract L* latents (layer 30)
    compute_pos_percentages.py              Adds active_per_pos_percent / active_all_pos_percent columns
    retag_aux.py                            Retags copular/auxiliary be/have VERB -> AUX (input to Fig. 7)

data/
  controlled_dataset/      The controlled dataset and its extracted latents (see "Controlled dataset")
    items/                       Template items, one TSV per construction
    latents_layer30/             Token-level L* activations, one CSV per construction x sentence variant
    important_act_per_pos_layer30.pkl  The per-PoS latent groups L*_c (layer 30) used throughout the paper

scripts/                   Shell entry points chaining the above (see "Running the pipeline")
requirements.txt
LICENSE
```

## Setup

```bash
pip install -r requirements.txt
```

You will also need:

- **UD English GUM treebank**: not vendored here. Clone it into your working
  data directory:
  ```bash
  git clone https://github.com/UniversalDependencies/UD_English-GUM.git
  ```
  GUM is distributed under CC BY 4.0 (with some subcorpora under more
  restrictive terms) - see the treebank's own repository for details.
- **Model/SAE access**: `meta-llama/Meta-Llama-3-8B` (Llama 3 Community
  License) and `EleutherAI/sae-llama-3-8b-32x`, both loaded from HuggingFace
  Hub at runtime (no local copy needed).
- **Treebank latents (optional)**: the token-level SAE activations extracted
  from GUM at layer 30 are released on HuggingFace as
  [`colinglab/UD_English-GUM-Latents_Meta-Llama-3-8B_L30`](https://huggingface.co/datasets/colinglab/UD_English-GUM-Latents_Meta-Llama-3-8B_L30).
  Download them to skip step 1 of the pipeline below.
- **Controlled dataset**: included in this repository under
  `data/controlled_dataset/` (see [Controlled dataset](#controlled-dataset)).

All scripts are plain argparse CLIs; run them from whatever working directory
holds your data (they don't assume they live next to your data files).

## Running the pipeline

Run from a data directory (with `UD_English-GUM/` alongside it) using the
scripts in `scripts/`, or call the underlying `src/` modules directly.

1. **Extract SAE latents** (`scripts/01_extract_latents.sh`): parses the GUM
   CoNLL-U files, runs LLaMA-3-8B + the SAE, and aligns subword activations to
   UD tokens -> `layer-wise-latents/latents_{split}_..._{layer}.parquet`.
   The layer-30 output of this step is available pre-extracted on
   [HuggingFace](https://huggingface.co/datasets/colinglab/UD_English-GUM-Latents_Meta-Llama-3-8B_L30).
2. **RQ1 one-vs-rest probing** (`scripts/02_run_onevsrest_probes.sh`): one
   L1-regularized logistic-regression classifier per PoS tag, 5-fold CV.
3. **RQ2 salience & coverage** (`src/coverage_and_results/coverage_analysis.py`):
   ranks latents by classifier coefficient, finds the smallest per-PoS latent
   set reaching 95% token coverage, and saves it as
   `important_act_per_pos_layer{N}.pkl`.
4. **RQ2 compact-feature classification**
   (`src/probing/probe_multiclass_cv.py`): multinomial classifier trained only
   on the union L* of the sets from step 3.
5. **RQ3 held-out validation** (`src/probing/probe_multiclass_train_test.py`
   + `src/coverage_and_results/coactivation_analysis.py`): trains on the GUM
   train split, evaluates on the held-out test split, and computes the
   cross-PoS co-activation matrix and distinctiveness scores.
6. **Controls and baselines** (`src/controls_and_baselines/`): lexical-identity
   control task, dense/static/majority baselines, and the random-latent
   overlap sweep (`scripts/04_run_random_overlap_baseline.sh`), see Section
   4.4/5.4 and Tables 2-3.
7. **Robustness checks** (optional): `scripts/03_run_multilayer_robustness.sh`
   repeats steps 4-5 at additional layers (Appendix A.1, Fig. 8, needs
   `visualize_probing_multilayer.py` to plot); `scripts/05_run_hparam_sweep.sh`
   sweeps the coverage threshold and C hyperparameter for the compact-feature
   multiclass probe; `scripts/06_run_onevsrest_hparam_sweep.sh` does the same
   sweep for the RQ1 one-vs-rest probes (needs the
   `important_act_per_pos_layer{N}_t{0.9,0.95,0.99}.pkl` files from step 3).
   Both sweep scripts use a GPU-accelerated PyTorch solver
   (`src/robustness/*_torch.py`) instead of sklearn, for speed.

## Controlled dataset

`data/controlled_dataset/` contains the 180-item controlled dataset of Section
3.1 (160 nouns from 16 semantic categories, evenly split between animate
and inanimate referents, plus 20 verbs) and the layer-30 SAE latents extracted
from it, as used for Table 1 and Figures 7 and 15-18.

**Items** (`items/*.tsv`), one file per construction:

| File | Base template (`sentence_1`) | Rows |
|---|---|---|
| `controlled_NOUN_there_is.tsv` | There is/are/was/were ([DET]) [NOUN] | 640 |
| `controlled_NOUN_i_see.tsv` | I see/saw [DET] [NOUN] | 640 |
| `controlled_NOUN_i_have.tsv` | I have/had ([DET]) [NOUN] | 640 |
| `controlled_VERB_i_verb.tsv` | I [VERB] | 40 |

Each noun is instantiated in singular/plural and present/past (4 rows per
noun); each verb in present/past (2 rows per verb). Every row has three
variants, built by adding one token at a time: `sentence_1` (base),
`sentence_2` (+ ADJ for nouns, + ADV for verbs) and `sentence_3` (+ final
punctuation). The remaining columns record the semantic category, animacy,
number, tense and whether the target starts with a vowel.

**Latents** (`latents_layer30/{items_stem}_sentence_{1,2,3}.csv`): one row per
UD token (Stanza tokenization/tagging, so `upos` is predicted, not gold), with
`sent_id` = row index in the items TSV, the CoNLL-U fields, one `act_<id>`
column per L* latent that fired at least once in that file (activation
strength, 0 = inactive), and `active_per_pos_percent` /
`active_all_pos_percent` (share of each PoS group L*_c active on the token).
Sentences were extracted without any prefix; Appendix B.3.1 (Fig. 19) reruns
the extraction with a `"1) "` prefix.

To regenerate (GPU needed):

```bash
python src/controlled_dataset/extract_controlled_latents.py \
    --input_dir data/controlled_dataset/items \
    --output_dir data/controlled_dataset/latents_layer30 \
    --pickle_path data/controlled_dataset/important_act_per_pos_layer30.pkl
python src/controlled_dataset/compute_pos_percentages.py \
    --input_dir data/controlled_dataset/latents_layer30 \
    --pickle_path data/controlled_dataset/important_act_per_pos_layer30.pkl
```

Figure 7 uses a copy in which Stanza's VERB tag on *be*/*have* is replaced by
AUX (activations unchanged):

```bash
python src/controlled_dataset/retag_aux.py \
    --input_dir data/controlled_dataset/latents_layer30 \
    --output_dir data/controlled_dataset/latents_layer30_aux \
    --pickle_path data/controlled_dataset/important_act_per_pos_layer30.pkl
```

## Citation

```bibtex
@inproceedings{bondielli-etal-2026-parts,
    title = "Parts-of-Speech as Emergent Categories in {SAE} Latent Space",
    author = "Bondielli, Alessandro  and
      Passaro, Lucia  and
      Auriemma, Serena  and
      Lenci, Alessandro",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.2656/",
    doi = "10.18653/2026.emnlp-main.2656",
    pages = "60465--60481",
    ISBN = "979-8-89176-459-0"
}
```

## License

MIT - see [LICENSE](LICENSE).
