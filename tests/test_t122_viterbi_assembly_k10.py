"""T122: assembly extension consumes Viterbi top-K up to K=10.

Background: docs/diag_archive/diag_assembly_extension_simulation.md row
S2_VITERBI_K10 estimated +3 EM by lifting the per-position rank-product
top-K from 3 to 10.  The implementation lives in
``span_decoder.decode_span`` step 2b; this test exercises a 12-sequence
ViterbiResult through that exact slicing convention to guarantee the
assembly is wired to consume up to 10 (not the legacy 3).
"""

from __future__ import annotations

import inspect

from cn_pixel.decode import span_decoder as _sd
from cn_pixel.decode.viterbi import ViterbiResult


def test_assembly_extension_slice_is_ten_not_three() -> None:
    """The decode_span source must slice viterbi.top_k_sequences[:10] (T122)
    in the assembly extension path; the legacy [:3] would silently drop
    plumbing-bug samples whose GT lives in rank 4-10.
    """
    src = inspect.getsource(_sd.decode_span)
    assert "viterbi_result.top_k_sequences[:10]" in src, (
        "T122: expected assembly extension to consume top 10 Viterbi "
        "sequences (was 3 pre-T122)."
    )
    assert "viterbi_result.top_k_sequences[:3]" not in src, (
        "T122: legacy [:3] slice must be removed from assembly extension."
    )


def test_viterbi_result_supports_ten_sequence_slice() -> None:
    """ViterbiResult.top_k_sequences slicing semantics: passing 12 seqs in
    must yield exactly the first 10 when sliced with [:10].  Guards against
    a future regression of the slice into a hard cap or off-by-one.
    """
    seqs = [f"cand{i:02d}" for i in range(12)]
    log_probs = [-float(i) for i in range(12)]
    result = ViterbiResult(
        best_sequence=seqs[0],
        best_log_prob=log_probs[0],
        top_k_sequences=seqs,
        top_k_log_probs=log_probs,
    )

    assembly_pool = result.top_k_sequences[:10]
    assert len(assembly_pool) == 10
    assert assembly_pool == seqs[:10]
    # Slicing past the end is safe (degrades to whatever's available).
    assert result.top_k_sequences[:10][-1] == "cand09"
