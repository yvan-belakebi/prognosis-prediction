#!/usr/bin/env bash
# Late fusion of the DeepGraphSurv models of the 5 main stains with one MADELEINE
# expert for the other stains, so every biopsy is scored from all its stains:
#   1. check that the 5 main-stain DeepGraphSurv models are scored on train, val and
#      test (vote_across_stains.sh does it: results/eval/{split}/<stain>/);
#   2. MADELEINE experts: a ridge Cox model on the frozen MADELEINE slide embeddings,
#      the mean over a biopsy's slides, fitted on train (slide_embedding_cox.py):
#        madeleine_others  slides of the other stains of STAINS only
#        madeleine_all     slides of every stain of STAINS (comparison)
#   3. late fusion (fuse_late.py: stacked ridge Cox on rank votes + stain presence,
#      fitted on val, scored on test):
#        late_fusion_main5                     the 5 DeepGraphSurv models only
#        late_fusion_main5_madeleine_others    + madeleine_others
#        late_fusion_main5_madeleine_all       + madeleine_all
#   4. paired test comparisons (compare_cindex.py) -> results/compare/.
#
# MAIN and the stains of STAINS (stain_config.sh) that are not in MAIN are the
# other stains. Outputs:
#   results/eval/slide_embedding/<expert>/     slide_embedding_cox.py outputs
#   results/eval/{split}/<expert>/risk_scores.csv
#   results/eval/<fusion>/                     fuse_late.py outputs
# A step whose output exists is skipped: delete it to redo.
#
# Usage: ./madeleine_fusion.sh
#        MADELEINE_FEATURES=path/to/slide_features_madeleine ./madeleine_fusion.sh
set -u
cd "$(dirname "$0")"
# LABELS_CSV, STAINS and stain_tag, as in training.
source stain_config.sh

MADELEINE_FEATURES=${MADELEINE_FEATURES:-/forskning/hbe/2023-517496/RegistryTilesAndFeatures/10x_256px_0px_overlap/slide_features_madeleine}
MAIN=("HE_HES|HE|HES" "PAS" "PASM" "Congo" "Trichrome|AFOG|Masson Trichrom")
T=${TAG_SUFFIX:-}

if [[ ! -d "$MADELEINE_FEATURES" ]]; then
    echo "No MADELEINE slide embeddings in $MADELEINE_FEATURES; set MADELEINE_FEATURES."
    exit 1
fi

# Main-stain tags, and the other stains: those of STAINS not in MAIN.
main_tags=()
for s in "${MAIN[@]}"; do main_tags+=("$(stain_tag "$s")"); done
others=()
for s in "${STAINS[@]}"; do
    [[ " ${main_tags[*]} " == *" $(stain_tag "$s") "* ]] || others+=("$s")
done
echo "=== main stains (DeepGraphSurv): ${MAIN[*]}"
echo "=== other stains (MADELEINE):    ${others[*]}"

# 1. The DeepGraphSurv scores of the main stains. A biopsy lacking a stain is
# handled by fuse_late.py (vote 0 + has_<stain>=0); a stain whose model was never
# scored is left out of the fusions.
scored=()
for tag in "${main_tags[@]}"; do
    ok=1
    for split in train val test; do
        [[ -f "results/eval/$split/$tag/risk_scores.csv" ]] || ok=0
    done
    if [[ $ok == 1 ]]; then
        scored+=("$tag")
    else
        echo "--- $tag: no scores in results/eval/{train,val,test}/$tag/ (run" \
             "./vote_across_stains.sh), left out of the fusions"
    fi
done
main_tags=("${scored[@]}")
if [[ ${#main_tags[@]} -eq 0 ]]; then
    echo "No main stain is scored; nothing to fuse."
    exit 1
fi

# 2. The MADELEINE experts. slide_embedding_cox.py writes <out>/<split>/; the scores
# are copied to results/eval/<split>/<expert>/, where fuse_late.py reads every model.
expert() {  # name stain...
    local name=$1$T
    shift
    local out="results/eval/slide_embedding/$name"
    if [[ -f "$out/summary.csv" ]]; then
        echo "=== $name: already fitted, reused"
    else
        echo "=== fitting $name on ${*}"
        mkdir -p "$out"
        python python_scripts/MIL/slide_embedding_cox.py \
            --features_path "$MADELEINE_FEATURES" --labels_csv "$LABELS_CSV" \
            --stains "$@" --aggregation mean --output_dir "$out" \
            > "$out/fit.log" 2>&1 \
            || { echo "!!! $name failed, see $out/fit.log"; exit 1; }
        grep -E "Slides with|biopsies:|lambda|C-index" "$out/fit.log"
    fi
    for split in train val test; do
        mkdir -p "results/eval/$split/$name"
        cp "$out/$split/risk_scores.csv" "results/eval/$split/$name/risk_scores.csv"
    done
}
expert madeleine_others "${others[@]}"
expert madeleine_all "${STAINS[@]}"

# 3. Late fusion.
fuse() {  # fusion_name model...
    local out="results/eval/$1"
    shift
    if [[ -f "$out/test/risk_scores.csv" ]]; then
        echo "=== $out: already fused, reused"
        return
    fi
    echo "=== late fusion -> $out (${*})"
    mkdir -p "$out"
    python python_scripts/evaluate_MIL/fuse_late.py \
        --models "$@" --pattern "results/eval/{split}/{model}/risk_scores.csv" \
        --method rank --output_dir "$out" > "$out/fuse.log" 2>&1 \
        || { echo "!!! $out failed, see $out/fuse.log"; exit 1; }
    sed -n '/^\[test\]/,$p' "$out/fuse.log"
}
fuse "late_fusion_main5$T" "${main_tags[@]}"
fuse "late_fusion_main5_madeleine_others$T" "${main_tags[@]}" "madeleine_others$T"
fuse "late_fusion_main5_madeleine_all$T" "${main_tags[@]}" "madeleine_all$T"

# 4. Paired test comparisons, on the biopsies both scored.
mkdir -p results/compare
compare() {  # name_a csv_a name_b csv_b
    local out="results/compare/${1}_vs_${3}_test.txt"
    python python_scripts/evaluate_MIL/compare_cindex.py \
        --inputs_a "$2" --inputs_b "$4" > "$out" 2>&1 \
        || { echo "!!! comparison failed, see $out"; return; }
    echo "--- $1 vs $3:"
    grep -E "^N=|C-index A|C-index B|Two-tailed" "$out"
}
fusion() { echo "results/eval/$1/test/risk_scores.csv"; }
f5=late_fusion_main5$T fo=late_fusion_main5_madeleine_others$T fa=late_fusion_main5_madeleine_all$T
compare "$fo" "$(fusion "$fo")" "$f5" "$(fusion "$f5")"   # what the other stains add
compare "$fa" "$(fusion "$fa")" "$f5" "$(fusion "$f5")"   # MADELEINE also on the main stains
compare "$fa" "$(fusion "$fa")" "$fo" "$(fusion "$fo")"
for tag in "${main_tags[@]}"; do   # fusion vs each single stain
    compare "$fo" "$(fusion "$fo")" "$tag" "results/eval/test/$tag/risk_scores.csv"
done
