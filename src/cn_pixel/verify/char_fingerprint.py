from __future__ import annotations

import codecs
import json
import math
import string
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..data.render import RenderConfig, pixelate_region, render_single_line

DEFAULT_CHARSET_SIZE = 4000
DEFAULT_BG_COLOR = "#FFFFFF"
DEFAULT_FG_COLOR = "#111111"
COMMON_SEED_CHARS = (
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子"
    "说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机"
    "当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正"
    "心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题"
    "党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她"
    "手角期根论运农指几九区强放决西被干做必战先回则任取据处理世车价师证带导争运笑更。！？，：；、"
    "“”‘’（）《》【】[]<>+-=*/#@&%_~·.:\"',"
)


@dataclass(frozen=True)
class CharFingerprintQuery:
    char: str
    distance: float
    rank: int


@dataclass
class CharFingerprintDB:
    font_path: str
    font_size: int
    block_size: int
    charset: tuple[str, ...]
    fingerprints: np.ndarray
    phase_offsets: tuple[int, ...]
    neighbor_contexts: tuple[tuple[str, str], ...]
    grid_shape: tuple[int, int]
    cell_size: tuple[int, int]
    estimated_char_width: float
    estimated_char_height: float
    bg_color: str = DEFAULT_BG_COLOR
    fg_color: str = DEFAULT_FG_COLOR
    build_seconds: float | None = None
    _binary_fingerprints: np.ndarray | None = field(default=None, init=False, repr=False)
    _fingerprint_norms: np.ndarray | None = field(default=None, init=False, repr=False)

    @property
    def binary_fingerprints(self) -> np.ndarray:
        """Lazily computed Otsu-binarized fingerprints (per-fingerprint adaptive
        threshold, not a global hard cutoff).

        T103 fix: previously used ``(fingerprints > 0.15).astype(float32)`` which
        gave all-ink binary on pixelated DB and made the binary RRF channel
        completely useless (silent regression: query Otsu vs DB hard-threshold
        mismatch since Phase 5/6).  Now matches the query path's per-image Otsu
        (see ``_image_to_feature_binarized``), restoring binary-channel
        discrimination for digit/letter spans where raw MSE has systematic
        bias toward ink-dense digits ('0'/'8'/'6').

        Convention matches the query path: ``1.0`` = ink (dark pixel),
        ``0.0`` = background.
        """
        if self._binary_fingerprints is None:
            n_chars, n_variants, _ = self.fingerprints.shape
            grid_width, grid_height = self.grid_shape
            result = np.zeros_like(self.fingerprints, dtype=np.float32)
            for ci in range(n_chars):
                for vi in range(n_variants):
                    fp = self.fingerprints[ci, vi]
                    # fingerprint values are 0..1 ink-density (1=full black).
                    # Convert to grayscale 0..255 for Otsu (0=black, 255=white)
                    # to match _image_to_feature_binarized's input domain.
                    gray = ((1.0 - fp.reshape((grid_height, grid_width))) * 255).astype(np.uint8)
                    thr = _otsu_threshold(gray)
                    # ink mask: gray <= thr means dark pixels (= ink).
                    result[ci, vi] = (gray <= thr).astype(np.float32).reshape(-1)
            self._binary_fingerprints = result
        return self._binary_fingerprints

    @property
    def fingerprint_norms(self) -> np.ndarray:
        """Lazily computed L2 norms of fingerprints, shape (n_charset, n_variants)."""
        if self._fingerprint_norms is None:
            self._fingerprint_norms = np.linalg.norm(self.fingerprints, axis=2)
        return self._fingerprint_norms


    @classmethod
    def build(
        cls,
        font_path: str,
        font_size: int,
        block_size: int,
        charset: Sequence[str] | None = None,
        fg_color: str = DEFAULT_FG_COLOR,
        bg_color: str = DEFAULT_BG_COLOR,
    ) -> CharFingerprintDB:
        started_at = time.perf_counter()
        resolved_charset = tuple(_normalize_charset(charset or build_default_charset()))
        if not resolved_charset:
            raise ValueError("charset must contain at least one character")

        font = ImageFont.truetype(str(font_path), font_size)
        cell_width, cell_height, estimated_char_width, estimated_char_height = _resolve_cell_geometry(font, font_size, block_size)
        grid_width = max(1, math.ceil(cell_width / block_size))
        grid_height = max(1, math.ceil(cell_height / block_size))
        phase_offsets = _build_phase_offsets(block_size)
        neighbor_contexts = _build_neighbor_contexts()
        prototype_feature = _image_to_feature(
            Image.new("RGB", (cell_width, cell_height), bg_color),
            grid_shape=(grid_width, grid_height),
            cell_size=(cell_width, cell_height),
            block_size=block_size,
        )

        num_variants = len(phase_offsets) * len(neighbor_contexts)
        fingerprints = np.zeros((len(resolved_charset), num_variants, prototype_feature.size), dtype=np.float32)
        for index, char in enumerate(resolved_charset):
            variant_index = 0
            for left_neighbor, right_neighbor in neighbor_contexts:
                for phase_offset in phase_offsets:
                    rendered = _render_slot_canvas(
                        char=char,
                        left_neighbor=left_neighbor,
                        right_neighbor=right_neighbor,
                        font=font,
                        slot_size=(cell_width, cell_height),
                        x_shift=phase_offset,
                        fg_color=fg_color,
                        bg_color=bg_color,
                    )
                    pixelated = pixelate_region(rendered, (0, 0, rendered.width, rendered.height), block_size=block_size)
                    center_slot = pixelated.crop((cell_width, 0, cell_width * 2, cell_height))
                    fingerprints[index, variant_index] = _image_to_feature(
                        center_slot,
                        grid_shape=(grid_width, grid_height),
                        cell_size=(cell_width, cell_height),
                        block_size=block_size,
                    )
                    variant_index += 1

        return cls(
            font_path=str(font_path),
            font_size=int(font_size),
            block_size=int(block_size),
            charset=resolved_charset,
            fingerprints=fingerprints,
            phase_offsets=phase_offsets,
            neighbor_contexts=neighbor_contexts,
            grid_shape=(grid_width, grid_height),
            cell_size=(cell_width, cell_height),
            estimated_char_width=float(estimated_char_width),
            estimated_char_height=float(estimated_char_height),
            bg_color=str(bg_color),
            fg_color=str(fg_color),
            build_seconds=time.perf_counter() - started_at,
        )

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            fingerprints=self.fingerprints,
            charset=np.array(self.charset, dtype="<U1"),
            metadata=json.dumps(
                {
                    "font_path": self.font_path,
                    "font_size": self.font_size,
                    "block_size": self.block_size,
                    "phase_offsets": list(self.phase_offsets),
                    "neighbor_contexts": [list(context) for context in self.neighbor_contexts],
                    "grid_shape": list(self.grid_shape),
                    "cell_size": list(self.cell_size),
                    "estimated_char_width": self.estimated_char_width,
                    "estimated_char_height": self.estimated_char_height,
                    "bg_color": self.bg_color,
                    "fg_color": self.fg_color,
                    "build_seconds": self.build_seconds,
                },
                ensure_ascii=False,
            ),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> CharFingerprintDB:
        with np.load(Path(path), allow_pickle=False) as payload:
            metadata = json.loads(str(payload["metadata"].item()))
            charset = tuple(str(item) for item in payload["charset"].tolist())
            # Back-compat: newer npz files may contain auxiliary arrays
            # (e.g. Phase 10 B v2 ``whitening_mean`` / ``whitening_matrix``)
            # that the post-rollback code does not consume.  Silently ignore
            # them so cached DBs continue to load without a rebuild.
            return cls(
                font_path=str(metadata["font_path"]),
                font_size=int(metadata["font_size"]),
                block_size=int(metadata["block_size"]),
                charset=charset,
                fingerprints=np.asarray(payload["fingerprints"], dtype=np.float32),
                phase_offsets=tuple(int(value) for value in metadata.get("phase_offsets", [0])),
                neighbor_contexts=tuple(tuple(str(item) for item in context) for context in metadata.get("neighbor_contexts", [["", ""]])),
                grid_shape=tuple(int(value) for value in metadata["grid_shape"]),
                cell_size=tuple(int(value) for value in metadata["cell_size"]),
                estimated_char_width=float(metadata["estimated_char_width"]),
                estimated_char_height=float(metadata["estimated_char_height"]),
                bg_color=str(metadata.get("bg_color", DEFAULT_BG_COLOR)),
                fg_color=str(metadata.get("fg_color", DEFAULT_FG_COLOR)),
                build_seconds=metadata.get("build_seconds"),
            )

    def query_position(
        self,
        pixelated_img: Image.Image | str | Path,
        span_bbox: tuple[int, int, int, int] | list[int],
        char_index: int,
        top_k: int = 20,
        char_count: int | None = None,
        render_params: dict[str, Any] | None = None,
        charset_prior: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Rank candidate characters for a single masked position.

        Parameters
        ----------
        charset_prior : dict[str, float] | None
            Optional per-character weights (higher = more plausible).  When
            supplied, the prior is applied to the **full-charset** RRF
            distance vector **before** the top-K cut — so in-set characters
            are guaranteed to compete for top-K slots even if their raw
            visual distance is high.  This fixes the top-K-before-prior
            design bug: without it, a 4000-char DB swamps the ~10 digits
            out of top-K=100 at coarse block sizes, and the downstream
            reweighting can only reorder characters already in top-K.

            Sentinel keys ``__cjk_boost__`` / ``__other_weight__`` are
            honoured per the CJK-block convention used elsewhere.  ``None``
            or ``{}`` is a strict no-op — behaviour matches the pre-fix
            query.
        """
        if char_index < 0:
            raise ValueError("char_index must be >= 0")

        image = _load_image(pixelated_img)
        left, top, right, bottom = [int(value) for value in span_bbox]
        # Phase 9 lattice fix: WeChat-style screenshot span_bbox values are
        # derived from CSS line-height (e.g. 45 px) which is taller than the
        # font-size (32 px) — the extra ~10 px is line-spacing padding above
        # the glyph row.  The pixelation mask only covers the actual glyph
        # rows, so the raw span_bbox includes a ~6-9 px clean (background-
        # only) margin on top.  Centering a 33-px slot on this padded bbox
        # places the glyph 4-5 px below the slot center, which destroys NCC
        # similarity to the prototype (lattice GT rank explodes from <10 to
        # ~2000-3500 for CJK bs=4).  We tighten the bbox in-place by trimming
        # rows/cols that are uniformly background, restoring lattice recall
        # without touching the DB build path.  Strict no-op when render_params
        # lacks bg_color or no padding is detected.
        tight = _tighten_span_bbox_to_content(
            image=image,
            span_bbox=(left, top, right, bottom),
            render_params=render_params,
        )
        left, top, right, bottom = tight
        # Synchronise render-layout mapping with the tightened bbox so the
        # PIL → screenshot scale_y stays consistent with the linear-division
        # path; otherwise the render-layout mapping still uses the original
        # padded bbox and the two query channels disagree on vertical
        # alignment.
        rp_tight: dict[str, Any] | None = render_params
        if render_params is not None and render_params.get("span_bbox") is not None:
            rp_tight = dict(render_params)
            rp_tight["span_bbox"] = list(tight)
        if char_count is None:
            span_width = max(1, right - left)
            char_count = max(char_index + 1, round(span_width / max(1.0, self.estimated_char_width)))

        # Collect raw features from both render-layout and linear-division.
        raw_features = _extract_query_features_from_render_layout(
            image=image,
            char_index=char_index,
            grid_shape=self.grid_shape,
            cell_size=self.cell_size,
            block_size=self.block_size,
            render_params=rp_tight,
        )
        raw_features.extend(_extract_query_features(
            image=image,
            span_bbox=(left, top, right, bottom),
            char_index=char_index,
            char_count=char_count,
            grid_shape=self.grid_shape,
            cell_size=self.cell_size,
            block_size=self.block_size,
        ))

        # Collect Otsu-binarized features (background-invariant).
        bin_features = _extract_query_features_from_render_layout(
            image=image,
            char_index=char_index,
            grid_shape=self.grid_shape,
            cell_size=self.cell_size,
            block_size=self.block_size,
            render_params=rp_tight,
            binarize=True,
        )
        bin_features.extend(_extract_query_features(
            image=image,
            span_bbox=(left, top, right, bottom),
            char_index=char_index,
            char_count=char_count,
            grid_shape=self.grid_shape,
            cell_size=self.cell_size,
            block_size=self.block_size,
            binarize=True,
        ))

        n = len(self.charset)

        # --- MSE distances (raw squeeze features vs raw DB) ---
        dists_mse = np.full(n, np.inf, dtype=np.float32)
        for qf in raw_features:
            vd = np.mean((self.fingerprints - qf) ** 2, axis=2).min(axis=1)
            dists_mse = np.minimum(dists_mse, vd)

        # --- Binarized MSE (binarized query vs binarized DB) ---
        dists_bin = np.full(n, np.inf, dtype=np.float32)
        fp_bin = self.binary_fingerprints
        for qf in bin_features:
            vd = np.mean((fp_bin - qf) ** 2, axis=2).min(axis=1)
            dists_bin = np.minimum(dists_bin, vd)

        # --- T123: shift-tolerant NCC rerank on top-K (Phase 9) ---
        # Pixel-wise MSE is alignment-sensitive: a 1-pixel cross-engine
        # render jitter shifts the entire grid and inflates MSE for the
        # correct character, dropping CJK GT chars to rank ~200-1700 in
        # a 4000-char DB at bs=4 (see diag_t123_query_position_ncc).  The
        # T92 ``shift_tolerant_ncc`` already handles this correctly in the
        # per_block + final-scoring path, but the lattice/recall path here
        # was still using raw MSE.  Option B: recompute distance with
        # shift-tolerant NCC on the top-K MSE candidates only (preserves
        # recall at low cost) and fuse the NCC ranks back into the RRF.
        #
        # We rerank on the union of (raw-MSE top-pool ∪ binary-MSE top-pool)
        # so a candidate that's a strong match in either MSE channel gets
        # the NCC channel computed.  Using ``top_k * 8`` (with a 400 floor)
        # keeps the pool ~1-2K wide for a typical lattice top_k=100 — large
        # enough to capture GT for CJK bs=4 cases (NCC-only diag shows GT
        # rank 53-381 in raw-MSE top-1000 for the three target cases).
        #
        # Only the *raw* shift-tolerant NCC is fused.  The binary NCC
        # channel is dropped because Otsu on a 9x9 downsampled grid loses
        # too much structural information to discriminate among CJK
        # candidates (NCC-only diag: bin-NCC rank 875-2147 vs raw-NCC
        # rank 53-381 on the same cases).  Fusing it would dilute the
        # raw-NCC signal via RRF averaging.
        ncc_rerank_k = max(int(top_k) * 8, 400)
        ncc_rerank_k = min(ncc_rerank_k, n)
        pool_mse = np.argsort(dists_mse)[:ncc_rerank_k]
        pool_bin = np.argsort(dists_bin)[:ncc_rerank_k]
        rerank_indices = np.unique(np.concatenate([pool_mse, pool_bin]))
        ncc_dist_raw = _shift_tolerant_ncc_distance_subset(
            features=raw_features,
            fingerprint_subset=self.fingerprints[rerank_indices],
            grid_shape=self.grid_shape,
            shift_range=2,
        )
        # Scatter NCC distances back to the full-charset axis; off-pool
        # candidates get ``np.inf`` distance (they're already ranked low
        # by MSE so they keep their position in the RRF tie-breaker).
        dists_ncc_raw = np.full(n, np.inf, dtype=np.float32)
        dists_ncc_raw[rerank_indices] = ncc_dist_raw

        # --- Weighted Reciprocal Rank Fusion (RRF) ---
        # 3-channel RRF:
        #   1. raw squeeze MSE  (legacy baseline)
        #   2. binarized MSE  (Phase 9 — bg-invariance + digit-span path)
        #   3. shift-tolerant raw NCC (T123 — alignment-tolerant rerank on
        #      the union of the two MSE-family pools)
        #
        # NCC keeps 2× weight: pixel MSE family is structurally alignment-
        # sensitive at bs=4 (1-px cross-engine jitter inflates MSE by ~30%
        # of the GT-vs-impostor gap), so the NCC channel remains the most
        # reliable per-position visual signal.  Each MSE-family channel
        # gets baseline weight 1× so NCC saturation can't dominate when
        # many candidates rank equally under both MSE variants.
        #
        # Phase 10 B v2 reimpl tested 2026-04-23 (5-channel with pad-aspect +
        # whitening): 0 net EM on 210 (16W/16L churn). Phone -2 (PCA-whitening
        # learns CJK distribution → digit subspace bias, confirms original
        # Phase 10 rollback rationale). CJK +2. Net null. Rolled back.
        ranks_mse = np.argsort(np.argsort(dists_mse))  # 0-based ranks
        ranks_bin = np.argsort(np.argsort(dists_bin))
        ranks_ncc_raw = np.argsort(np.argsort(dists_ncc_raw))
        rrf_k = 60  # standard RRF constant
        rrf_score = (
            1.0 / (rrf_k + ranks_mse)
            + 1.0 / (rrf_k + ranks_bin)
            + 2.0 / (rrf_k + ranks_ncc_raw)
        )
        # Higher RRF score = better candidate; convert to distance (lower=better)
        combined = -rrf_score

        # --- Charset-prior pre-filter (before top-K) --------------------
        # Applied on the full-charset distance vector so in-set characters
        # are never trimmed out of contention by the top-K cut.  The prior
        # is a multiplicative weight on the RRF *similarity* score (not on
        # the distance).  Because ``combined = -rrf_score`` is always
        # non-positive, multiplying by weight is sign-safe:
        #
        #   * weight = 1.0    -> combined unchanged (in-set stays put)
        #   * weight = 0.001  -> combined *= 0.001 (out-of-set pushed
        #                        toward 0 i.e. ranked worse, as sorts ascending)
        #
        # This is the correct likelihood semantics: if L(c) is likelihood
        # and the prior boost is w, the posterior is w * L(c), so in
        # distance space (= -log L) it becomes ``-log(w) + d``; equivalently
        # at the rrf_score level (a similarity proxy) it's ``w * rrf_score``.
        # We operate on the ``combined = -rrf_score`` form directly.
        #
        # This intentionally does NOT shift-and-divide: shifting by the
        # raw-minimum would give the top-raw character d_shift = 0, so
        # even with weight = 1e-3 it would retain d_min — and any CJK
        # character that happens to be the raw top-1 would survive as the
        # top after reweighting.  The multiplicative-on-similarity form
        # penalises out-of-set chars uniformly regardless of raw rank.
        if charset_prior:
            weights = _resolve_prior_weights(self.charset, charset_prior)
            safe_weights = np.maximum(weights, 1e-9)
            # combined is <= 0 (combined = -rrf_score, rrf_score > 0).
            # Multiplying by a small weight shrinks the magnitude toward 0,
            # i.e. pushes ``combined`` up in a sort-ascending order.
            combined = (combined * safe_weights).astype(np.float32)

        top_indices = np.argsort(combined)[: max(1, min(top_k, n))]
        return [
            {
                "char": self.charset[index],
                "distance": float(combined[index]),
                "rank": rank,
            }
            for rank, index in enumerate(top_indices.tolist())
        ]

    def query_all_positions(
        self,
        pixelated_img: Image.Image | str | Path,
        span_bbox: tuple[int, int, int, int] | list[int],
        char_count: int,
        top_k: int = 20,
        render_params: dict[str, Any] | None = None,
        charset_priors: list[dict[str, float] | None] | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Batch form of ``query_position`` covering every position in a span.

        When *charset_priors* is provided, ``charset_priors[i]`` is passed
        through to the per-position query as a *pre-filter* prior — applied
        before top-K, so in-set characters are protected from trimming.
        """
        def _prior_for(i: int) -> dict[str, float] | None:
            if charset_priors is None:
                return None
            if i >= len(charset_priors):
                return None
            return charset_priors[i]

        return [
            self.query_position(
                pixelated_img=pixelated_img,
                span_bbox=span_bbox,
                char_index=char_index,
                top_k=top_k,
                char_count=char_count,
                render_params=render_params,
                charset_prior=_prior_for(char_index),
            )
            for char_index in range(char_count)
        ]


def _shift_tolerant_ncc_distance_subset(
    features: list[np.ndarray],
    fingerprint_subset: np.ndarray,
    grid_shape: tuple[int, int],
    shift_range: int = 2,
) -> np.ndarray:
    """Vectorized shift-tolerant NCC distance for a subset of fingerprints.

    Parameters
    ----------
    features : list[np.ndarray]
        Query feature vectors, each shape ``(grid_h * grid_w,)`` (flat).
    fingerprint_subset : np.ndarray
        Subset of DB fingerprints, shape ``(K, n_variants, grid_h * grid_w)``.
    grid_shape : (grid_w, grid_h)
        Layout of the flat feature axis (matches CharFingerprintDB.grid_shape).
    shift_range : int
        Search ``(dx, dy) in [-shift_range, shift_range]^2`` on the grid; the
        same convention used by :func:`block_match.shift_tolerant_ncc`.

    Returns
    -------
    np.ndarray
        ``(K,)`` float32 vector of distances ``= 1 - max_ncc_over_(variants×shifts×features)``.
        Distance is in ``[0, 2]``; lower is better.  When ``features`` is
        empty (no query feature could be extracted), returns ``np.inf`` for
        every candidate so the caller's RRF gets a well-defined "absent"
        signal instead of a degenerate zero distance.
    """
    K = int(fingerprint_subset.shape[0])
    if K == 0 or not features:
        return np.full((K,), np.inf, dtype=np.float32)

    grid_w, grid_h = grid_shape
    H, W = int(grid_h), int(grid_w)
    n_variants = int(fingerprint_subset.shape[1])
    # Reshape DB to (K, n_variants, H, W).
    fp_2d = fingerprint_subset.reshape(K, n_variants, H, W).astype(np.float32, copy=False)

    max_r = max(0, min(int(shift_range), H - 1, W - 1))

    # Track best NCC across (features × variants × shifts).
    best_ncc = np.full((K,), -2.0, dtype=np.float32)

    for qf in features:
        qf_arr = np.asarray(qf, dtype=np.float32)
        if qf_arr.size != H * W:
            # Skip features that don't match the grid layout (defensive —
            # all query extractors emit grid_h*grid_w-sized features).
            continue
        q_2d = qf_arr.reshape(H, W)

        for dy in range(-max_r, max_r + 1):
            if dy >= 0:
                qy_s, qy_e = dy, H
                cy_s, cy_e = 0, H - dy
            else:
                qy_s, qy_e = 0, H + dy
                cy_s, cy_e = -dy, H

            for dx in range(-max_r, max_r + 1):
                if dx >= 0:
                    qx_s, qx_e = dx, W
                    cx_s, cx_e = 0, W - dx
                else:
                    qx_s, qx_e = 0, W + dx
                    cx_s, cx_e = -dx, W

                if qy_e <= qy_s or qx_e <= qx_s:
                    continue

                q_view = q_2d[qy_s:qy_e, qx_s:qx_e]
                c_view = fp_2d[:, :, cy_s:cy_e, cx_s:cx_e]
                n_elem = q_view.size  # == c_view.shape[-1] * c_view.shape[-2]
                if n_elem < 2:
                    # NCC is undefined on a single element (zero variance).
                    continue

                q_flat = q_view.reshape(-1)
                q_mean = float(q_flat.mean())
                q_centered = q_flat - q_mean
                q_norm = float(np.sqrt(np.dot(q_centered, q_centered)))
                if q_norm == 0.0:
                    # Constant query patch -> NCC undefined for every cand.
                    continue

                c_flat = c_view.reshape(K, n_variants, n_elem)
                c_mean = c_flat.mean(axis=2, keepdims=True)
                c_centered = c_flat - c_mean
                c_norm = np.sqrt(np.einsum("kvi,kvi->kv", c_centered, c_centered))

                numer = np.einsum("kvi,i->kv", c_centered, q_centered)
                # Avoid divide-by-zero on constant variants.
                with np.errstate(divide="ignore", invalid="ignore"):
                    ncc_kv = numer / (c_norm * q_norm)
                ncc_kv = np.where(np.isfinite(ncc_kv), ncc_kv, -2.0)
                ncc_k = ncc_kv.max(axis=1)
                np.maximum(best_ncc, ncc_k.astype(np.float32), out=best_ncc)

    # Clamp to [-1, 1] then convert to distance in [0, 2].
    best_ncc = np.clip(best_ncc, -1.0, 1.0)
    return (1.0 - best_ncc).astype(np.float32)


def _resolve_prior_weights(
    charset: Sequence[str],
    charset_prior: dict[str, float],
) -> np.ndarray:
    """Resolve a charset_prior into a weight vector aligned with *charset*.

    Per-character rules (same convention as ``_apply_charset_prior`` /
    ``_reweight_by_charset_prior``)::

        if ch in prior and not ch.startswith("__"):   weight = prior[ch]
        elif "\\u4e00" <= ch <= "\\u9fff" and "__cjk_boost__" in prior:
                                                      weight = prior["__cjk_boost__"]
        else:                                         weight = prior.get(
                                                            "__other_weight__", 1.0
                                                      )

    The last branch only fires when the prior declares at least one of
    ``__cjk_boost__`` / ``__other_weight__``; without either sentinel the
    prior is treated as sparse (characters not listed keep weight 1.0)
    so it stays a strict no-op for absent characters.

    Returns a ``np.float32`` array of shape ``(len(charset),)``.
    """
    cjk_boost = charset_prior.get("__cjk_boost__")
    has_other = "__other_weight__" in charset_prior
    other_weight = float(charset_prior.get("__other_weight__", 1.0))
    default_weight = other_weight if (cjk_boost is not None or has_other) else 1.0

    weights = np.full(len(charset), default_weight, dtype=np.float32)
    for i, ch in enumerate(charset):
        if ch in charset_prior and not ch.startswith("__"):
            weights[i] = float(charset_prior[ch])
        elif cjk_boost is not None and "\u4e00" <= ch <= "\u9fff":
            weights[i] = float(cjk_boost)
    return weights


def build_default_charset(limit: int = DEFAULT_CHARSET_SIZE) -> list[str]:
    counter = Counter(_iter_repo_chars())
    ordered = [char for char, _ in counter.most_common(limit)]
    seen = set(ordered)

    for char in string.digits + string.ascii_letters + COMMON_SEED_CHARS:
        if char not in seen:
            ordered.append(char)
            seen.add(char)
            if len(ordered) >= limit:
                return ordered

    for char in _iter_gb2312_chars():
        if char in seen:
            continue
        ordered.append(char)
        seen.add(char)
        if len(ordered) >= limit:
            break
    return ordered


def _iter_repo_chars() -> Iterable[str]:
    repo_root = Path(__file__).resolve().parents[3]
    text_files = [
        repo_root / "data" / "raw" / "comments_real.txt",
        repo_root / "data" / "raw" / "comments_500.txt",
        repo_root / "data" / "raw" / "lexicon_extended_v2.txt",
    ]
    jsonl_files = [
        repo_root / "data" / "raw" / "long_context_samples.jsonl",
    ]

    for path in text_files:
        if not path.exists():
            continue
        yield from _filter_chars(path.read_text(encoding="utf-8"))

    for path in jsonl_files:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            yield from _filter_chars(str(row.get("text", "")))

    for path in sorted((repo_root / "data" / "synthetic").rglob("metadata.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            yield from _filter_chars(str(row.get("text", "")))
            yield from _filter_chars(str(row.get("masked_text", "")))


def _filter_chars(text: str) -> Iterable[str]:
    for char in text:
        if char.isspace():
            continue
        yield char


def _iter_gb2312_chars() -> Iterable[str]:
    decoder = codecs.getdecoder("gb2312")
    for lead in range(0xB0, 0xF8):
        for trail in range(0xA1, 0xFF):
            try:
                char, _ = decoder(bytes([lead, trail]))
            except UnicodeDecodeError:
                continue
            if len(char) != 1 or char.isspace():
                continue
            yield char


def _normalize_charset(charset: Sequence[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for item in charset:
        text = str(item)
        if len(text) != 1 or text in seen:
            continue
        seen.add(text)
        ordered.append(text)
    return ordered


def _resolve_cell_geometry(
    font: ImageFont.FreeTypeFont,
    font_size: int,
    block_size: int,
) -> tuple[int, int, float, float]:
    sample_chars = ["测", "国", "A", "8", "界", "哈"]
    widths: list[int] = []
    heights: list[int] = []
    probe = Image.new("L", (font_size * 3, font_size * 3), 255)
    draw = ImageDraw.Draw(probe)
    for char in sample_chars:
        left, top, right, bottom = draw.textbbox((0, 0), char, font=font)
        widths.append(max(1, right - left))
        heights.append(max(1, bottom - top))

    estimated_char_width = max(widths)
    estimated_char_height = max(heights)
    cell_width = max(estimated_char_width + 2, block_size * 2)
    cell_height = max(estimated_char_height + 2, block_size * 2)
    return int(cell_width), int(cell_height), float(estimated_char_width), float(estimated_char_height)


def _build_phase_offsets(block_size: int) -> tuple[int, ...]:
    return (0,)


def _build_neighbor_contexts() -> tuple[tuple[str, str], ...]:
    return (
        ("", ""),
        ("一", ""),
        ("", "一"),
        ("一", "一"),
        ("国", ""),
        ("", "国"),
        ("国", "国"),
        ("的", ""),
        ("", "的"),
        ("的", "的"),
    )


def _render_slot_canvas(
    char: str,
    left_neighbor: str,
    right_neighbor: str,
    font: ImageFont.FreeTypeFont,
    slot_size: tuple[int, int],
    x_shift: int = 0,
    fg_color: str = DEFAULT_FG_COLOR,
    bg_color: str = DEFAULT_BG_COLOR,
) -> Image.Image:
    slot_width, height = slot_size
    image = Image.new("RGB", (slot_width * 3, height), bg_color)
    draw = ImageDraw.Draw(image)
    _draw_centered_glyph(draw, font, left_neighbor, slot_origin=0, slot_width=slot_width, height=height, fg_color=fg_color)
    _draw_centered_glyph(draw, font, char, slot_origin=slot_width, slot_width=slot_width, height=height, x_shift=x_shift, fg_color=fg_color)
    _draw_centered_glyph(draw, font, right_neighbor, slot_origin=slot_width * 2, slot_width=slot_width, height=height, fg_color=fg_color)
    return image


def _draw_centered_glyph(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.FreeTypeFont,
    char: str,
    slot_origin: int,
    slot_width: int,
    height: int,
    x_shift: int = 0,
    fg_color: str = DEFAULT_FG_COLOR,
) -> None:
    if not char:
        return
    left, top, right, bottom = draw.textbbox((0, 0), char, font=font)
    glyph_width = max(1, right - left)
    glyph_height = max(1, bottom - top)
    x = int(slot_origin + (slot_width - glyph_width) / 2 - left + x_shift)
    y = int((height - glyph_height) / 2 - top)
    draw.text((x, y), char, fill=fg_color, font=font)


def _image_to_feature(
    image: Image.Image,
    grid_shape: tuple[int, int],
    cell_size: tuple[int, int],
    block_size: int,
) -> np.ndarray:
    resized = image.convert("L").resize(cell_size, resample=Image.Resampling.NEAREST)
    intrinsic_w = max(1, resized.width // max(1, block_size))
    intrinsic_h = max(1, resized.height // max(1, block_size))
    reduced = resized.resize((intrinsic_w, intrinsic_h), resample=Image.Resampling.BOX)
    grid_width, grid_height = grid_shape
    pooled = reduced.resize((grid_width, grid_height), resample=Image.Resampling.BOX)
    array = np.asarray(pooled, dtype=np.float32)
    return (1.0 - array / 255.0).reshape(-1)


def _otsu_threshold(gray_array: np.ndarray) -> int:
    """Compute Otsu's optimal binarization threshold."""
    hist = np.histogram(gray_array.ravel(), bins=256, range=(0, 256))[0].astype(np.float64)
    total = gray_array.size
    if total == 0:
        return 128
    sum_total = float(np.sum(np.arange(256, dtype=np.float64) * hist))
    sum_bg = 0.0
    weight_bg = 0
    max_var = 0.0
    best_t = 128
    for t in range(256):
        weight_bg += hist[t]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += t * hist[t]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var > max_var:
            max_var = var
            best_t = t
    return best_t


def _image_to_feature_binarized(
    image: Image.Image,
    grid_shape: tuple[int, int],
    cell_size: tuple[int, int],
    block_size: int,
) -> np.ndarray:
    """Like _image_to_feature but with Otsu binarization.

    Eliminates background color differences (green vs white) by converting
    to binary ink/no-ink before downsampling.  The resulting grid values
    represent the fraction of ink pixels per cell — a pure structural feature.
    """
    resized = image.convert("L").resize(cell_size, resample=Image.Resampling.NEAREST)
    arr = np.asarray(resized, dtype=np.uint8)
    thresh = _otsu_threshold(arr)
    # Pixels darker than threshold → ink (255), else background (0)
    binary = np.where(arr <= thresh, np.uint8(255), np.uint8(0))
    binary_img = Image.fromarray(binary, mode="L")
    intrinsic_w = max(1, binary_img.width // max(1, block_size))
    intrinsic_h = max(1, binary_img.height // max(1, block_size))
    reduced = binary_img.resize((intrinsic_w, intrinsic_h), resample=Image.Resampling.BOX)
    grid_width, grid_height = grid_shape
    pooled = reduced.resize((grid_width, grid_height), resample=Image.Resampling.BOX)
    array = np.asarray(pooled, dtype=np.float32)
    return (array / 255.0).reshape(-1)


def _crop_char_position(
    image: Image.Image,
    span_bbox: tuple[int, int, int, int],
    char_index: int,
    char_count: int,
) -> Image.Image:
    if char_count < 1:
        raise ValueError("char_count must be >= 1")
    if char_index >= char_count:
        raise ValueError(f"char_index must be < char_count, got {char_index} vs {char_count}")

    left, top, right, bottom = span_bbox
    span_width = max(1, right - left)
    start_x = left + round((char_index * span_width) / char_count)
    end_x = left + round(((char_index + 1) * span_width) / char_count)
    if end_x <= start_x:
        end_x = start_x + 1
    start_x = max(0, min(start_x, image.width - 1))
    end_x = max(start_x + 1, min(end_x, image.width))
    top = max(0, min(top, image.height - 1))
    bottom = max(top + 1, min(bottom, image.height))
    return image.crop((start_x, top, end_x, bottom))


def _crop_char_position_variants(
    image: Image.Image,
    span_bbox: tuple[int, int, int, int],
    char_index: int,
    char_count: int,
    block_size: int,
) -> list[Image.Image]:
    if char_count < 1:
        raise ValueError("char_count must be >= 1")

    left, top, right, bottom = span_bbox
    span_width = max(1, right - left)
    start_x = left + round((char_index * span_width) / char_count)
    end_x = left + round(((char_index + 1) * span_width) / char_count)
    width = max(1, end_x - start_x)
    shift_unit = max(1, block_size // 2)

    crops: list[Image.Image] = []
    seen_boxes: set[tuple[int, int, int, int]] = set()
    for shift in (-shift_unit, 0, shift_unit):
        shifted_start = start_x + shift
        shifted_end = shifted_start + width
        shifted_start = max(0, min(shifted_start, image.width - 1))
        shifted_end = max(shifted_start + 1, min(shifted_end, image.width))
        clipped_top = max(0, min(top, image.height - 1))
        clipped_bottom = max(clipped_top + 1, min(bottom, image.height))
        box = (shifted_start, clipped_top, shifted_end, clipped_bottom)
        if box in seen_boxes:
            continue
        seen_boxes.add(box)
        crops.append(image.crop(box))
    return crops


def _extract_query_features(
    image: Image.Image,
    span_bbox: tuple[int, int, int, int],
    char_index: int,
    char_count: int,
    grid_shape: tuple[int, int],
    cell_size: tuple[int, int],
    block_size: int,
    binarize: bool = False,
) -> list[np.ndarray]:
    feat_fn = _image_to_feature_binarized if binarize else _image_to_feature
    features: list[np.ndarray] = []
    for crop in _crop_slot_position_variants(
        image=image,
        span_bbox=span_bbox,
        char_index=char_index,
        char_count=char_count,
        cell_size=cell_size,
        block_size=block_size,
    ):
        features.append(
            feat_fn(
                crop,
                grid_shape=grid_shape,
                cell_size=cell_size,
                block_size=block_size,
            )
        )
    if features:
        return features
    left, top, right, bottom = span_bbox
    span = image.crop((left, top, right, bottom)).convert("L")
    return [
        feat_fn(
            span,
            grid_shape=grid_shape,
            cell_size=cell_size,
            block_size=block_size,
        )
    ]


def _extract_query_features_from_render_layout(
    image: Image.Image,
    char_index: int,
    grid_shape: tuple[int, int],
    cell_size: tuple[int, int],
    block_size: int,
    render_params: dict[str, Any] | None,
    binarize: bool = False,
) -> list[np.ndarray]:
    if not render_params:
        return []
    template_text = render_params.get("template_text")
    mask_start = render_params.get("mask_start")
    if template_text is None or mask_start is None:
        return []

    config = RenderConfig(
        font_path=str(render_params["font_path"]),
        font_size=int(render_params["font_size"]),
        line_width=int(render_params.get("line_width", render_params.get("img_width", image.width))),
        line_spacing=int(render_params.get("line_spacing", 8)),
        text_color=str(render_params.get("fg_color", render_params.get("text_color", DEFAULT_FG_COLOR))),
        bg_color=str(render_params.get("bg_color", DEFAULT_BG_COLOR)),
    )
    layout = render_single_line(str(template_text), config)
    layout_index = int(mask_start) + char_index
    if layout_index < 0 or layout_index >= len(layout.char_bboxes):
        return []
    bbox = layout.char_bboxes[layout_index]
    if bbox is None:
        return []

    left, top, right, bottom = bbox

    # Map PIL layout coordinates to actual screenshot coordinates using
    # span_bbox as the anchor.  PIL layout produces char bboxes relative
    # to its own rendered image, which may differ from the screenshot
    # coordinate system (e.g. Chromium-rendered WeChat screenshots).
    span_bbox = render_params.get("span_bbox")
    mask_end = render_params.get("mask_end")
    if span_bbox is not None and mask_end is not None:
        ms = int(mask_start)
        me = int(mask_end)
        pil_mask_bboxes = [
            layout.char_bboxes[i]
            for i in range(ms, min(me, len(layout.char_bboxes)))
            if layout.char_bboxes[i] is not None
        ]
        if pil_mask_bboxes:
            pil_left = min(b[0] for b in pil_mask_bboxes)
            pil_top = min(b[1] for b in pil_mask_bboxes)
            pil_right = max(b[2] for b in pil_mask_bboxes)
            pil_bottom = max(b[3] for b in pil_mask_bboxes)

            pil_w = max(1, pil_right - pil_left)
            pil_h = max(1, pil_bottom - pil_top)
            real_left, real_top, real_right, real_bottom = (
                int(span_bbox[0]), int(span_bbox[1]),
                int(span_bbox[2]), int(span_bbox[3]),
            )
            real_w = max(1, real_right - real_left)
            real_h = max(1, real_bottom - real_top)

            scale_x = real_w / pil_w
            scale_y = real_h / pil_h

            left = int(round(real_left + (left - pil_left) * scale_x))
            right = int(round(real_left + (right - pil_left) * scale_x))
            top = int(round(real_top + (top - pil_top) * scale_y))
            bottom = int(round(real_top + (bottom - pil_top) * scale_y))

    feat_fn = _image_to_feature_binarized if binarize else _image_to_feature
    features: list[np.ndarray] = []
    for crop in _crop_slot_from_bbox_variants(
        image=image,
        bbox=(left, top, right, bottom),
        cell_size=cell_size,
        block_size=block_size,
    ):
        features.append(
            feat_fn(
                crop,
                grid_shape=grid_shape,
                cell_size=cell_size,
                block_size=block_size,
            )
        )
    return features


def _crop_slot_position_variants(
    image: Image.Image,
    span_bbox: tuple[int, int, int, int],
    char_index: int,
    char_count: int,
    cell_size: tuple[int, int],
    block_size: int,
) -> list[Image.Image]:
    left, top, right, bottom = span_bbox
    span_width = max(1, right - left)
    start_x = left + round((char_index * span_width) / char_count)
    end_x = left + round(((char_index + 1) * span_width) / char_count)
    center_x = (start_x + end_x) / 2.0
    center_y = (top + bottom) / 2.0
    return _crop_slot_windows(
        image=image,
        center_x=center_x,
        center_y=center_y,
        cell_size=cell_size,
        block_size=block_size,
    )


def _crop_slot_from_bbox_variants(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    cell_size: tuple[int, int],
    block_size: int,
) -> list[Image.Image]:
    left, top, right, bottom = bbox
    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    return _crop_slot_windows(
        image=image,
        center_x=center_x,
        center_y=center_y,
        cell_size=cell_size,
        block_size=block_size,
    )


def _crop_slot_windows(
    image: Image.Image,
    center_x: float,
    center_y: float,
    cell_size: tuple[int, int],
    block_size: int,
) -> list[Image.Image]:
    slot_width, slot_height = cell_size
    x_shift = max(1, block_size // 2)
    y_shift = max(1, block_size // 4)

    crops: list[Image.Image] = []
    seen_boxes: set[tuple[int, int, int, int]] = set()
    for dx in (-x_shift, 0, x_shift):
        for dy in (-y_shift, 0, y_shift):
            box = _resolve_fixed_box(
                image=image,
                center_x=center_x + dx,
                center_y=center_y + dy,
                width=slot_width,
                height=slot_height,
            )
            if box in seen_boxes:
                continue
            seen_boxes.add(box)
            crops.append(image.crop(box))
    return crops


def _parse_hex_color(value: str | None) -> tuple[int, int, int] | None:
    """Best-effort #RRGGBB → (r,g,b); returns None for unparseable input."""
    if not value:
        return None
    text = str(value).strip()
    if text.startswith("#"):
        text = text[1:]
    if len(text) != 6:
        return None
    try:
        return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))
    except ValueError:
        return None


def _tighten_span_bbox_to_content(
    image: Image.Image,
    span_bbox: tuple[int, int, int, int],
    render_params: dict[str, Any] | None,
    bg_tolerance: int = 20,
) -> tuple[int, int, int, int]:
    """Trim background-only rows/cols off ``span_bbox`` so the returned bbox
    hugs the actual pixelated content.

    WeChat-style screenshots set the span_bbox to the CSS line-box (height
    ≈ line-height, e.g. 45 px) which is taller than the glyph row (≈ 32 px
    for fs=32).  The pixelation mask only covers the glyph rows, so the
    bbox carries 6-9 px of clean background padding above the content.
    Centering a fingerprint slot on the padded bbox displaces the glyph by
    ~5 px from the slot center and destroys NCC similarity to the
    DB prototype (lattice GT rank explodes from <10 to ~2000-3500 for CJK
    bs=4 spans — see Phase 9 lattice-fix audit).

    The trim uses ``render_params['bg_color']`` to detect background pixels
    via a per-channel max-diff threshold (defaults to 20 / 255).  When the
    bg color is missing or the bbox already hugs the content, this returns
    *span_bbox* unchanged — strict no-op.

    Cropping is symmetric (top + bottom + left + right); we never *extend*
    the bbox.  If the entire span looks uniform background (no detectable
    content), we return *span_bbox* unchanged so downstream consumers see
    the same input as before.
    """
    if not render_params:
        return tuple(int(v) for v in span_bbox)
    bg_rgb = _parse_hex_color(render_params.get("bg_color"))
    if bg_rgb is None:
        return tuple(int(v) for v in span_bbox)

    left, top, right, bottom = (int(v) for v in span_bbox)
    # Clip to image bounds.
    left = max(0, min(left, image.width - 1))
    right = max(left + 1, min(right, image.width))
    top = max(0, min(top, image.height - 1))
    bottom = max(top + 1, min(bottom, image.height))
    if right - left < 2 or bottom - top < 2:
        return (left, top, right, bottom)

    span = np.asarray(image.crop((left, top, right, bottom)))
    if span.ndim != 3 or span.shape[2] < 3:
        return (left, top, right, bottom)
    bg_arr = np.array(bg_rgb, dtype=np.int16).reshape(1, 1, 3)
    diff = np.abs(span[..., :3].astype(np.int16) - bg_arr).max(axis=2)
    nonbg = diff > int(bg_tolerance)
    if not nonbg.any():
        return (left, top, right, bottom)
    rows = np.where(nonbg.any(axis=1))[0]
    cols = np.where(nonbg.any(axis=0))[0]
    new_top = top + int(rows.min())
    new_bottom = top + int(rows.max()) + 1
    new_left = left + int(cols.min())
    new_right = left + int(cols.max()) + 1
    # Safety: never inflate the bbox.
    new_left = max(left, new_left)
    new_top = max(top, new_top)
    new_right = min(right, new_right)
    new_bottom = min(bottom, new_bottom)
    if new_right <= new_left or new_bottom <= new_top:
        return (left, top, right, bottom)
    return (new_left, new_top, new_right, new_bottom)


def _resolve_fixed_box(
    image: Image.Image,
    center_x: float,
    center_y: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    half_width = width / 2.0
    half_height = height / 2.0
    left = int(round(center_x - half_width))
    top = int(round(center_y - half_height))
    right = left + width
    bottom = top + height

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > image.width:
        shift = right - image.width
        left = max(0, left - shift)
        right = image.width
    if bottom > image.height:
        shift = bottom - image.height
        top = max(0, top - shift)
        bottom = image.height

    if right <= left:
        right = min(image.width, left + 1)
    if bottom <= top:
        bottom = min(image.height, top + 1)
    return left, top, right, bottom


def _load_image(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as handle:
        return handle.convert("RGB")
