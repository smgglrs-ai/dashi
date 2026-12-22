#!/bin/bash
# Run Verus deductive verification on verus-verified/ (dashi)
#
# Unlike Kani (bounded model checking), Verus proves properties for ALL
# possible inputs using SMT-based deductive verification. The integer/bit
# tier lives here; float properties stay with proptest (gradient gates).
#
# Prerequisites:
#   Download Verus release from https://github.com/verus-lang/verus/releases
#   Unzip to ~/.local/verus/ (or set VERUS_PATH)
#   Rust stable toolchain: rustup install 1.96.0
#
# Verus is allowed on the laptop (the Kani/cbmc ban does not apply), but
# the box has an OOM history: each module verification runs capped under
# systemd-run (MemoryMax=16G, MemorySwapMax=0, timeout 10 min) when
# systemd-run is available. Set VERUS_UNCAPPED=1 to bypass (fishtank).

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VERUS_CRATE="$PROJECT_ROOT/verus-verified"

# Find Verus binary
VERUS_BIN="${VERUS_PATH:-$HOME/.local/verus/verus-x86-linux}/verus"

if [ ! -x "$VERUS_BIN" ]; then
    echo "Error: Verus binary not found at $VERUS_BIN"
    echo "Download from: https://github.com/verus-lang/verus/releases"
    echo "Unzip to: ~/.local/verus/ or set VERUS_PATH"
    exit 1
fi

# Print version for reproducibility
echo "Verus: $($VERUS_BIN --version 2>&1 | head -3)"

# ---- Capped invocation ---------------------------------------------------
run_verus() {
    local modfile="$1"
    if [ "$VERUS_UNCAPPED" = "1" ] || ! command -v systemd-run >/dev/null 2>&1; then
        (cd "$VERUS_CRATE" && "$VERUS_BIN" "$modfile" 2>&1)
    else
        systemd-run --user --pipe --working-directory="$VERUS_CRATE" \
            -p MemoryMax=16G -p MemorySwapMax=0 \
            timeout 600 "$VERUS_BIN" "$modfile" 2>&1
    fi
}

# ---- Drift detection ------------------------------------------------------
echo ""
echo "=== Drift Detection ==="

KANI_COUNT=$(grep -rn '#\[kani::proof\]' --include='*.rs' \
    "$PROJECT_ROOT"/dashi-* 2>/dev/null | wc -l)
VERUS_COUNT=$(grep -c 'proof fn' "$VERUS_CRATE"/src/*.rs 2>/dev/null | awk -F: '{s+=$2} END {print s}')

echo "Kani harnesses:  $KANI_COUNT"
echo "Verus proofs:    $VERUS_COUNT"

# Kani harnesses (integer-tier crates) without a named Verus counterpart.
# INFO, not a failure: the float-tier backwards kernels in dashi-kernels
# are proptest-gated by design; only the integer-tier harnesses need a
# Verus mirror, and the batcher/adamw/param_store ones have theirs.
KANI_NAMES=$(grep -rn '#\[kani::proof\]' --include='*.rs' -A3 \
    "$PROJECT_ROOT"/dashi-data "$PROJECT_ROOT"/dashi-opt "$PROJECT_ROOT"/dashi-model \
    2>/dev/null | grep 'fn ' | grep -oP 'fn \w+' | sed 's/^fn //' | sort -u)

VERUS_TEXT=$(cat "$VERUS_CRATE"/src/*.rs 2>/dev/null)

echo ""
echo "Kani harnesses without a named Verus counterpart (INFO):"
while IFS= read -r h; do
    [ -z "$h" ] && continue
    if ! echo "$VERUS_TEXT" | grep -q "$h"; then
        echo "  $h"
    fi
done <<< "$KANI_NAMES"

# ---- Struct field drift ---------------------------------------------------
echo ""
echo "=== Struct Field Drift Detection ==="
DRIFT_ERRORS=0

# Tier rule: the Verus model re-declares the INTEGER/STRUCTURAL fields
# (u*/usize/nat/Seq) and deliberately drops float/string/reference fields
# (those are the proptest + string tiers). Drift = any of:
#   (a) a field the Verus model HAS is missing from the source struct
#       (the model drifted away from the source), or
#   (b) a source INTEGER field is missing from the Verus model
#       (an un-modeled structural field appeared in the source).
# Rule (b) has an EXPLICIT allowlist per struct ($5): fields whose
# abstraction is documented in the Verus module header. Editing the
# allowlist is a review-visible act -- it cannot rot silently.
check_struct_fields() {
    local src_struct="$1"
    local verus_struct="$2"
    local source_file="$3"
    local verus_file="$4"
    local allowed="${5:-}"

    local src_fields=$(sed -n "/struct ${src_struct}/,/^}/p" "$source_file" \
        | grep -oP '^\s*(pub )?\w+(\??):' | sed 's/^\s*//;s/^pub //;s/?:$//;s/:$//' | sort -u)
    local verus_fields=$(sed -n "/struct ${verus_struct}/,/^}/p" "$verus_file" \
        | grep -oP '^\s*(pub )?\w+(\??):' | sed 's/^\s*//;s/^pub //;s/?:$//;s/:$//' | sort -u)

    if [ -z "$src_fields" ] || [ -z "$verus_fields" ]; then
        echo "  DRIFT: ${src_struct}/${verus_struct} -- not found in both source and Verus model"
        DRIFT_ERRORS=$((DRIFT_ERRORS + 1))
        return
    fi

    # (a) verus field missing from source
    local missing_from_src=$(comm -23 <(echo "$verus_fields") <(echo "$src_fields"))
    if [ -n "$missing_from_src" ]; then
        echo "  DRIFT: ${src_struct} -- fields in Verus model but NOT in source:"
        echo "$missing_from_src" | sed 's/^/    /'
        DRIFT_ERRORS=$((DRIFT_ERRORS + 1))
    fi

    # (b) source INTEGER field missing from the verus model (allowlist
    #     entries are documented abstractions, reported as INFO)
    local src_int_fields
    src_int_fields=$(echo "$src_fields" \
        | while IFS= read -r f; do
            [ -z "$f" ] && continue
            t=$(sed -n "/struct ${src_struct}/,/^}/p" "$source_file" \
                | grep -P "^\s*(pub )?${f}(\??):" | grep -oP ':\s*\S+' | head -1)
            case "$t" in
                *u8*|*u16*|*u32*|*u64*|*usize*|*i8*|*i16*|*i32*|*i64*|*isize*|*bool*|*"Vec<us"*)
                    echo "$f"
                    ;;
            esac
        done)
    local missing_from_verus=$(comm -23 <(echo "$src_int_fields") <(echo "$verus_fields"))
    if [ -n "$missing_from_verus" ]; then
        local unallowed=$(comm -23 <(echo "$missing_from_verus") <(echo "$allowed"))
        local merely_allowed=$(comm -12 <(echo "$missing_from_verus") <(echo "$allowed"))
        if [ -n "$merely_allowed" ]; then
            echo "  INFO: ${src_struct} -- documented abstractions (not modeled):"
            echo "$merely_allowed" | sed 's/^/    /'
        fi
        if [ -n "$unallowed" ]; then
            echo "  DRIFT: ${src_struct} -- INTEGER fields in source but NOT in Verus model:"
            echo "$unallowed" | sed 's/^/    /'
            DRIFT_ERRORS=$((DRIFT_ERRORS + 1))
        fi
    fi
}

check_struct_fields "SplitMix64" "SplitMix64" \
    "$PROJECT_ROOT/dashi-data/src/lib.rs" \
    "$VERUS_CRATE/src/splitmix64.rs"

check_struct_fields "CorpusBatcher" "CorpusBatcher" \
    "$PROJECT_ROOT/dashi-data/src/corpus.rs" \
    "$VERUS_CRATE/src/batcher.rs"

check_struct_fields "AdamW" "AdamWState" \
    "$PROJECT_ROOT/dashi-opt/src/lib.rs" \
    "$VERUS_CRATE/src/adamw.rs"

check_struct_fields "ParamEntry" "ParamEntry" \
    "$PROJECT_ROOT/dashi-model/src/param_store.rs" \
    "$VERUS_CRATE/src/param_store.rs" \
    "shape"

# ---- Function-name drift ----------------------------------------------------
echo ""
echo "=== Function Name Drift Detection ==="

# Every load-bearing source function must appear in the Verus crate
# (as a spec fn, proof fn, or in the model's doc contract).
check_fn_exists() {
    local fn_name="$1"
    local verus_file="$2"
    if ! grep -q "$fn_name" "$verus_file" 2>/dev/null; then
        echo "  DRIFT: ${fn_name} has no Verus counterpart in $verus_file"
        DRIFT_ERRORS=$((DRIFT_ERRORS + 1))
    fi
}

check_fn_exists "next_u64" "$VERUS_CRATE/src/splitmix64.rs"
check_fn_exists "doc_rank" "$VERUS_CRATE/src/splitmix64.rs"
check_fn_exists "shard_doc_ids" "$VERUS_CRATE/src/splitmix64.rs"
check_fn_exists "window_start" "$VERUS_CRATE/src/batcher.rs"
check_fn_exists "batch_at" "$VERUS_CRATE/src/batcher.rs"
check_fn_exists "well_formed" "$VERUS_CRATE/src/adamw.rs"
check_fn_exists "step" "$VERUS_CRATE/src/adamw.rs"
check_fn_exists "from_specs" "$VERUS_CRATE/src/param_store.rs"
check_fn_exists "view_at" "$VERUS_CRATE/src/param_store.rs"
check_fn_exists "view_mut_at" "$VERUS_CRATE/src/param_store.rs"

if [ "$DRIFT_ERRORS" -gt 0 ]; then
    echo ""
    echo "DRIFT DETECTED: $DRIFT_ERRORS issue(s) -- fix the Verus model or re-sync with the source."
    exit 1
else
    echo "  All struct fields and load-bearing function names are in sync."
fi

# ---- Run Verus verification --------------------------------------------------
echo ""
echo "=== Running Verus Verification ==="

MODULES=(
    splitmix64
    batcher
    adamw
    param_store
)

TOTAL_VERIFIED=0
TOTAL_ERRORS=0

for mod in "${MODULES[@]}"; do
    echo ""
    echo "--- src/${mod}.rs ---"
    OUTPUT=$(run_verus "src/${mod}.rs")

    V=$(echo "$OUTPUT" | grep -oP '\d+ verified' | grep -oP '\d+' || echo 0)
    E=$(echo "$OUTPUT" | grep -oP '\d+ errors' | grep -oP '\d+' || echo 0)
    echo "verification results:: ${V} verified, ${E} errors"

    TOTAL_VERIFIED=$((TOTAL_VERIFIED + V))
    TOTAL_ERRORS=$((TOTAL_ERRORS + E))

    if [ "$E" -gt 0 ] || [ "$V" -eq 0 ]; then
        echo "$OUTPUT" | grep -E "^error|-->|not satisfied" | head -20
    fi
done

echo ""
echo "=== Summary ==="
echo "Total: $TOTAL_VERIFIED verified, $TOTAL_ERRORS errors"

if [ "$TOTAL_ERRORS" -gt 0 ] || [ "$TOTAL_VERIFIED" -eq 0 ]; then
    exit 1
fi
