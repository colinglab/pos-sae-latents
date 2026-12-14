"""
Extract SAE latents for the controlled dataset (Section 3.1 / 5.3, Table 1, Fig. 7).

For every items TSV in --input_dir (data/controlled_dataset/items/) and each of
its sentence_1/2/3 columns, the sentences are tagged and parsed with Stanza,
written to a temporary CoNLL-U file, and passed through the same
subword-to-UD-token alignment used for the treebank
(src/extraction/extract_latents.py). Only the columns of latents in L*
(the union of the per-PoS sets in important_act_per_pos_layer{N}.pkl) are kept.

Output: one CSV per (items file, sentence column), named
    {items_stem}_{sentence_col}.csv
e.g. controlled_NOUN_there_is_sentence_1.csv. Run compute_pos_percentages.py on
the output directory afterwards to add the active_per_pos_percent /
active_all_pos_percent columns found in data/controlled_dataset/latents_layer30/.

--prefix prepends a string to every sentence before extraction. The released
CSVs use no prefix; the first-token demonstration in Appendix B.3.1 (Fig. 19)
uses --prefix "1) ".
"""
import os
import sys
import argparse
import pickle

import pandas as pd
import stanza
from sparsify import Sae
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "extraction"))
from extract_latents import parse_conllu, conllu_to_token_df, extract_latents_aligned  # noqa: E402

SENTENCE_COLS = ["sentence_1", "sentence_2", "sentence_3"]


def sentences_to_conllu(df, sentence_col, nlp, prefix=""):
    parts = []
    for idx, row in df.iterrows():
        doc = nlp(prefix + row[sentence_col])
        for sent in doc.sentences:
            sent.sent_id = str(idx)
        parts.append("{:C}".format(doc))
    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description="Extract SAE latents for the controlled dataset.")
    parser.add_argument("--input_dir", required=True,
                        help="Directory containing the items TSVs (data/controlled_dataset/items).")
    parser.add_argument("--output_dir", required=True, help="Output directory for the CSVs.")
    parser.add_argument("--pickle_path", required=True,
                        help="important_act_per_pos_layer{N}.pkl (L* sets) from coverage_analysis.py.")
    parser.add_argument("--layer_n", type=int, default=30, help="Transformer layer / SAE hookpoint.")
    parser.add_argument("--model_id", default="meta-llama/Meta-Llama-3-8B")
    parser.add_argument("--sae_id", default="EleutherAI/sae-llama-3-8b-32x")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prefix", default="",
                        help='String prepended to every sentence (Appendix B.3.1 uses "1) ").')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    with open(args.pickle_path, "rb") as fh:
        important_act_per_pos = pickle.load(fh)
    important_acts_all = {feat for latents in important_act_per_pos.values() for feat in latents}

    print("Loading stanza pipeline...")
    nlp = stanza.Pipeline("en")

    print(f"Loading SAE ({args.sae_id}, layers.{args.layer_n})...")
    sae = Sae.load_from_hub(args.sae_id, hookpoint=f"layers.{args.layer_n}").to(args.device)

    print(f"Loading {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id).to(args.device)

    tsv_files = sorted(f for f in os.listdir(args.input_dir) if f.endswith(".tsv"))
    if not tsv_files:
        print("No TSV files found in input_dir.")
        return

    tmp_conllu = os.path.join(args.output_dir, "_tmp.conllu")

    for tsv_file in tsv_files:
        df = pd.read_csv(os.path.join(args.input_dir, tsv_file), sep="\t")
        stem = os.path.splitext(tsv_file)[0]
        print(f"\n=== {tsv_file} ===")

        for sent_col in SENTENCE_COLS:
            if sent_col not in df.columns:
                print(f"  '{sent_col}' not found, skipping.")
                continue
            print(f"  Processing sentence column: {sent_col}")

            with open(tmp_conllu, "w") as fh:
                fh.write(sentences_to_conllu(df, sent_col, nlp, prefix=args.prefix))
            token_df = conllu_to_token_df(parse_conllu(tmp_conllu))

            acts_df = extract_latents_aligned(
                token_df, model, tokenizer, sae, args.device,
                hidden_layer=args.layer_n, window=0,
            )
            keep_act_cols = [c for c in acts_df.columns if c in important_acts_all]

            final_df = pd.concat([token_df, acts_df[keep_act_cols]], axis=1)
            final_df["sentence_col"] = sent_col

            out_path = os.path.join(args.output_dir, f"{stem}_{sent_col}.csv")
            final_df.to_csv(out_path, index=False)
            print(f"  Saved: {out_path}")

    if os.path.exists(tmp_conllu):
        os.remove(tmp_conllu)
    print("\nDone.")


if __name__ == "__main__":
    main()
