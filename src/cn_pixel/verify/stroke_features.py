"""Stroke direction feature extraction for Chinese character recognition.

Extracts gradient-based and structural features from pixelated block grids,
providing an alternative distance metric to raw-pixel MSE matching.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .char_fingerprint import CharFingerprintDB, _image_to_feature


def extract_stroke_features(block_grid: np.ndarray) -> np.ndarray:
    """Extract stroke direction features from a block grid.

    Parameters
    ----------
    block_grid : ndarray
        (H, W) grayscale ink-density values where 1=ink, 0=bg,
        or (H, W, 3) RGB (will be averaged to grayscale).

    Returns
    -------
    ndarray
        1-D float32 feature vector (16 dimensions).
    """
    # Convert to grayscale if needed
    if block_grid.ndim == 3:
        gray = block_grid.mean(axis=-1)
    else:
        gray = block_grid.copy()

    gray = gray.astype(np.float32)

    # Guard against degenerate grids (1-pixel wide/tall)
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return np.zeros(16, dtype=np.float32)

    # 1. Horizontal gradient (detects vertical strokes)
    h_grad = np.diff(gray, axis=1)  # (H, W-1)

    # 2. Vertical gradient (detects horizontal strokes)
    v_grad = np.diff(gray, axis=0)  # (H-1, W)

    # 3. Diagonal gradients (detects 撇捺)
    d1 = gray[1:, 1:] - gray[:-1, :-1]  # top-left to bottom-right
    d2 = gray[1:, :-1] - gray[:-1, 1:]  # top-right to bottom-left

    # 4. Quadrant statistics (4 quadrants, mean+std each)
    mid_h = gray.shape[0] // 2
    mid_w = gray.shape[1] // 2
    quadrants = [
        gray[:mid_h, :mid_w],    # top-left
        gray[:mid_h, mid_w:],    # top-right
        gray[mid_h:, :mid_w],    # bottom-left
        gray[mid_h:, mid_w:],    # bottom-right
    ]
    quad_stats: list[float] = []
    for q in quadrants:
        if q.size > 0:
            quad_stats.extend([float(q.mean()), float(q.std())])
        else:
            quad_stats.extend([0.0, 0.0])

    # 5. Assemble feature vector (16-D)
    features = [
        float(gray.mean()),               # overall density
        float(gray.std()),                 # density variance
        float(np.abs(h_grad).mean()),      # horizontal change intensity
        float(np.abs(v_grad).mean()),      # vertical change intensity
        float(np.abs(d1).mean()),          # diagonal-1 intensity
        float(np.abs(d2).mean()),          # diagonal-2 intensity
        float(h_grad.sum()),               # net horizontal gradient (asymmetry)
        float(v_grad.sum()),               # net vertical gradient (asymmetry)
    ] + quad_stats                          # 8 quadrant stats

    return np.array(features, dtype=np.float32)


class StrokeFeatureDB:
    """Pre-computed stroke features for the charset.

    Analogous to ``CharFingerprintDB`` but uses gradient/structural features
    with cosine distance instead of raw pixel MSE.
    """

    def __init__(
        self,
        charset: tuple[str, ...],
        features: np.ndarray,
        block_size: int,
        font_size: int,
        grid_shape: tuple[int, int],
        cell_size: tuple[int, int],
        build_seconds: float | None = None,
    ):
        self.charset = charset
        self.features = features          # (N_chars, D)
        self.block_size = block_size
        self.font_size = font_size
        self.grid_shape = grid_shape      # (grid_width, grid_height)
        self.cell_size = cell_size
        self.build_seconds = build_seconds

        # Pre-compute norms for cosine distance
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self._normalized = features / norms

    # ------------------------------------------------------------------ build
    @classmethod
    def build_from_fingerprint_db(
        cls,
        fp_db: CharFingerprintDB,
    ) -> "StrokeFeatureDB":
        """Build stroke features from an existing fingerprint DB.

        Reshapes each character's flattened fingerprint back to 2-D and
        extracts stroke features.  Uses variant 0 (default phase/neighbor).
        """
        started = time.perf_counter()
        grid_w, grid_h = fp_db.grid_shape  # (width, height)
        n_chars = len(fp_db.charset)

        # Determine feature dimensionality from a probe
        probe = np.zeros((grid_h, grid_w), dtype=np.float32)
        feat_dim = extract_stroke_features(probe).shape[0]

        features = np.zeros((n_chars, feat_dim), dtype=np.float32)
        for i in range(n_chars):
            # Use variant 0 (default phase/neighbor context)
            flat = fp_db.fingerprints[i, 0, :]
            block_grid = flat.reshape(grid_h, grid_w)
            features[i] = extract_stroke_features(block_grid)

        elapsed = time.perf_counter() - started
        return cls(
            charset=fp_db.charset,
            features=features,
            block_size=fp_db.block_size,
            font_size=fp_db.font_size,
            grid_shape=fp_db.grid_shape,
            cell_size=fp_db.cell_size,
            build_seconds=elapsed,
        )

    @classmethod
    def build_multivariant_from_fingerprint_db(
        cls,
        fp_db: CharFingerprintDB,
    ) -> "StrokeFeatureDB":
        """Build stroke features using ALL variants from the fingerprint DB.

        Stores (N_chars, N_variants, D) internally, enabling min-distance
        matching across neighbor contexts (analogous to fingerprint approach).
        """
        started = time.perf_counter()
        grid_w, grid_h = fp_db.grid_shape
        n_chars = len(fp_db.charset)
        n_variants = fp_db.fingerprints.shape[1]

        probe = np.zeros((grid_h, grid_w), dtype=np.float32)
        feat_dim = extract_stroke_features(probe).shape[0]

        # Build per-variant features
        all_features = np.zeros((n_chars, n_variants, feat_dim), dtype=np.float32)
        for i in range(n_chars):
            for v in range(n_variants):
                flat = fp_db.fingerprints[i, v, :]
                block_grid = flat.reshape(grid_h, grid_w)
                all_features[i, v] = extract_stroke_features(block_grid)

        # For the main features array, use variant 0 (for compatibility)
        elapsed = time.perf_counter() - started
        obj = cls(
            charset=fp_db.charset,
            features=all_features[:, 0, :],
            block_size=fp_db.block_size,
            font_size=fp_db.font_size,
            grid_shape=fp_db.grid_shape,
            cell_size=fp_db.cell_size,
            build_seconds=elapsed,
        )
        obj._all_variant_features = all_features  # (N, V, D)
        # Normalize all variants
        norms = np.linalg.norm(all_features, axis=2, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        obj._all_variant_normalized = all_features / norms  # (N, V, D)
        return obj

    def rank_char_multivariant(self, query_features: list[np.ndarray], target_char: str) -> int:
        """Rank *target_char* using best-of-variants cosine distance.

        *query_features* is a list of 1-D stroke feature vectors (one per
        query variant).  For each charset char, takes the minimum cosine
        distance across all (query_variant, db_variant) pairs.
        """
        if not hasattr(self, "_all_variant_normalized"):
            # Fallback to single-variant
            best = len(self.charset)
            for qf in query_features:
                best = min(best, self.rank_char(qf, target_char))
            return best

        try:
            char_idx = self.charset.index(target_char)
        except ValueError:
            return len(self.charset)

        # (N, V, D)
        all_norm = self._all_variant_normalized
        distances = np.full(len(self.charset), np.inf, dtype=np.float32)

        for qf in query_features:
            q = qf.astype(np.float32)
            q_norm = np.linalg.norm(q)
            if q_norm < 1e-8:
                continue
            q_normalized = q / q_norm
            # (N, V) similarities
            sims = np.einsum("nvd,d->nv", all_norm, q_normalized)
            # best similarity per char
            best_sim = sims.max(axis=1)  # (N,)
            dist = 1.0 - best_sim
            distances = np.minimum(distances, dist)

        sorted_indices = np.argsort(distances)
        positions = np.where(sorted_indices == char_idx)[0]
        return int(positions[0]) if len(positions) > 0 else len(self.charset)

    # ----------------------------------------------------------------- query
    def query(
        self,
        query_feature: np.ndarray,
        top_k: int = 200,
    ) -> list[dict[str, Any]]:
        """Find closest characters by cosine distance.

        Returns list of dicts with keys: char, distance, rank.
        """
        q = query_feature.astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm < 1e-8:
            # Zero query -- return arbitrary order
            indices = np.arange(min(top_k, len(self.charset)))
            return [
                {"char": self.charset[int(idx)], "distance": 1.0, "rank": rank}
                for rank, idx in enumerate(indices)
            ]
        q_normalized = q / q_norm

        # Cosine similarity -> distance = 1 - similarity
        similarities = self._normalized @ q_normalized
        distances = 1.0 - similarities

        top_k_clamped = max(1, min(top_k, len(self.charset)))
        top_indices = np.argsort(distances)[:top_k_clamped]
        return [
            {
                "char": self.charset[int(idx)],
                "distance": float(distances[idx]),
                "rank": rank,
            }
            for rank, idx in enumerate(top_indices)
        ]

    def rank_char(self, query_feature: np.ndarray, target_char: str) -> int:
        """Return the rank (0-based) of *target_char* among all charset chars.

        Returns len(charset) if the character is not in the charset.
        """
        q = query_feature.astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm < 1e-8:
            return len(self.charset)
        q_normalized = q / q_norm
        similarities = self._normalized @ q_normalized
        distances = 1.0 - similarities
        sorted_indices = np.argsort(distances)

        try:
            char_idx = self.charset.index(target_char)
        except ValueError:
            return len(self.charset)

        rank_positions = np.where(sorted_indices == char_idx)[0]
        if len(rank_positions) == 0:
            return len(self.charset)
        return int(rank_positions[0])

    # ---------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            features=self.features,
            charset=np.array(self.charset, dtype="<U1"),
            metadata=json.dumps(
                {
                    "block_size": self.block_size,
                    "font_size": self.font_size,
                    "grid_shape": list(self.grid_shape),
                    "cell_size": list(self.cell_size),
                    "build_seconds": self.build_seconds,
                },
                ensure_ascii=False,
            ),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "StrokeFeatureDB":
        with np.load(Path(path), allow_pickle=False) as payload:
            metadata = json.loads(str(payload["metadata"].item()))
            charset = tuple(str(c) for c in payload["charset"].tolist())
            return cls(
                charset=charset,
                features=np.asarray(payload["features"], dtype=np.float32),
                block_size=int(metadata["block_size"]),
                font_size=int(metadata["font_size"]),
                grid_shape=tuple(int(v) for v in metadata["grid_shape"]),
                cell_size=tuple(int(v) for v in metadata["cell_size"]),
                build_seconds=metadata.get("build_seconds"),
            )


# -------------- helper: query feature from image -------------------------
def extract_query_stroke_from_image(
    fp_db: CharFingerprintDB,
    pixelated_img: Image.Image,
    span_bbox: tuple[int, int, int, int],
    char_index: int,
    char_count: int,
) -> np.ndarray:
    """Extract stroke features for a query character position in a pixelated image.

    Re-uses the fingerprint DB's grid geometry to produce a block grid, then
    computes stroke features from it.
    """
    from .char_fingerprint import _crop_char_position

    grid_w, grid_h = fp_db.grid_shape
    crop = _crop_char_position(pixelated_img, span_bbox, char_index, char_count)
    flat = _image_to_feature(
        crop,
        grid_shape=fp_db.grid_shape,
        cell_size=fp_db.cell_size,
        block_size=fp_db.block_size,
    )
    block_grid = flat.reshape(grid_h, grid_w)
    return extract_stroke_features(block_grid)


def extract_query_stroke_features(
    fp_db: CharFingerprintDB,
    pixelated_img: Image.Image,
    char_index: int,
    render_params: dict[str, Any] | None = None,
    char_count: int | None = None,
    span_bbox: tuple[int, int, int, int] | None = None,
) -> list[np.ndarray]:
    """Extract stroke features for a query position, matching fingerprint's crop variants.

    Uses render-layout extraction (more accurate) when *render_params* are
    available, falling back to simple span-bbox cropping.  Returns a list of
    stroke feature vectors (one per crop variant) suitable for multivariant
    matching.
    """
    from .char_fingerprint import (
        _extract_query_features_from_render_layout,
        _extract_query_features,
    )

    grid_w, grid_h = fp_db.grid_shape

    # Try render-layout first (matches what fingerprint query_position does)
    query_feats = _extract_query_features_from_render_layout(
        image=pixelated_img,
        char_index=char_index,
        grid_shape=fp_db.grid_shape,
        cell_size=fp_db.cell_size,
        block_size=fp_db.block_size,
        render_params=render_params,
    )

    # Fallback to simple span-bbox crop
    if not query_feats and span_bbox is not None:
        if char_count is None:
            left, top, right, bottom = span_bbox
            span_width = max(1, right - left)
            char_count = max(char_index + 1, round(span_width / max(1.0, fp_db.estimated_char_width)))
        query_feats = _extract_query_features(
            image=pixelated_img,
            span_bbox=span_bbox,
            char_index=char_index,
            char_count=char_count,
            grid_shape=fp_db.grid_shape,
            cell_size=fp_db.cell_size,
            block_size=fp_db.block_size,
        )

    if not query_feats:
        return [np.zeros(16, dtype=np.float32)]

    # Convert each flat fingerprint feature to 2D grid, then extract stroke features
    stroke_feats: list[np.ndarray] = []
    for flat in query_feats:
        block_grid = flat.reshape(grid_h, grid_w)
        stroke_feats.append(extract_stroke_features(block_grid))
    return stroke_feats


# ---------------------------------------------------------------------------
# T93 — Stroke log-likelihood channel (parallel to T92 NCC log-likelihood)
# ---------------------------------------------------------------------------


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [-1, 1]; 0 when either side has zero norm."""
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    sim = float(np.dot(af, bf) / (na * nb))
    if sim > 1.0:
        return 1.0
    if sim < -1.0:
        return -1.0
    return sim


def score_candidate_stroke_log_likelihood(
    candidate: str,
    pixelated_img: Image.Image,
    render_params: dict[str, Any],
    stroke_db: "StrokeFeatureDB",
    fp_db: CharFingerprintDB,
    noise_sigma: float = 0.3,
    span_bbox: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Structural stroke-feature log-likelihood of ``p(obs | candidate)`` (T93).

    Parallel evidence channel to the pixel-NCC log-likelihood from T92.
    For every character position ``i`` in *candidate*:

      1.  Look up the candidate character's pre-computed stroke feature in
          ``stroke_db`` (built by ``build_*_from_fingerprint_db``).  For
          multivariant DBs, we use the best-matching variant.
      2.  Extract query stroke features for position ``i`` from the
          pixelated image (re-using the fingerprint DB's crop geometry via
          :func:`extract_query_stroke_features`).
      3.  Compute cosine similarity — best across (query_variant, db_variant)
          pairs — on the raw stroke feature vectors.

    The span-level stroke similarity is the mean over positions in
    ``[-1, 1]``, and the log-likelihood follows the same Gaussian form
    used by the T92 NCC channel so the two signals compose cleanly::

        log_likelihood = (stroke_similarity - 1) / (2 * sigma^2)

    Parameters
    ----------
    candidate : str
        Masked-span candidate text.
    pixelated_img : PIL.Image.Image
        The full pixelated image.
    render_params : dict
        Same contract as T92 (``font_path``, ``font_size``, ``block_size``,
        ``span_bbox``, ``mask_start``, ``mask_end``, ``template_text``).
    stroke_db : StrokeFeatureDB
        Pre-built stroke feature database (typically multivariant).
    fp_db : CharFingerprintDB
        Fingerprint DB providing crop geometry + render-layout for query
        feature extraction.  Must share ``grid_shape`` / ``cell_size`` /
        ``block_size`` with *stroke_db* (they always do when both are
        built from the same fingerprint DB).
    noise_sigma : float, default 0.3
        Gaussian noise scale.  Slightly wider than T92 (0.2) because
        stroke features are lower-dimensional and noisier per-position.
    span_bbox : tuple, optional
        Span bbox override; falls back to ``render_params["span_bbox"]``.

    Returns
    -------
    dict
        ``stroke_similarity`` : float in ``[-1, 1]`` — mean cosine similarity.
        ``log_likelihood``    : float in ``(-inf, 0]``.
        ``feature_dim``       : int — stroke feature vector dimensionality.
        ``n_positions``       : int — positions actually scored.
        ``per_position_sim``  : list[float] — per-char cosine similarity.
        ``noise_sigma``       : float — sigma actually used.
    """
    sigma = max(float(noise_sigma), 1e-6)
    feat_dim = int(stroke_db.features.shape[1])
    empty = {
        "stroke_similarity": 0.0,
        "log_likelihood": (0.0 - 1.0) / (2.0 * sigma * sigma),
        "feature_dim": feat_dim,
        "n_positions": 0,
        "per_position_sim": [],
        "noise_sigma": sigma,
    }
    if not candidate:
        return empty

    # Resolve span_bbox — prefer render_params, fall back to explicit arg.
    sbbox: tuple[int, int, int, int] | None = None
    if "span_bbox" in render_params and render_params["span_bbox"] is not None:
        b = render_params["span_bbox"]
        sbbox = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
    elif span_bbox is not None:
        sbbox = (int(span_bbox[0]), int(span_bbox[1]), int(span_bbox[2]), int(span_bbox[3]))

    char_count = len(candidate)

    # Charset index lookup for stroke_db (tuple.index is O(N), cache via dict)
    charset_index: dict[str, int] = {
        ch: i for i, ch in enumerate(stroke_db.charset)
    }

    # DB-side features: prefer multivariant if available.
    has_multivariant = hasattr(stroke_db, "_all_variant_features")
    db_all_variants: np.ndarray | None = getattr(
        stroke_db, "_all_variant_features", None
    )  # (N, V, D) or None

    per_pos_sim: list[float] = []
    for i, ch in enumerate(candidate):
        db_idx = charset_index.get(ch, -1)
        if db_idx < 0:
            # Out-of-charset character: contribute sim=0 (neutral), keeps
            # the span score computable without a silent drop.
            per_pos_sim.append(0.0)
            continue

        # Query-side: list of stroke features (one per crop variant).
        query_feats = extract_query_stroke_features(
            fp_db=fp_db,
            pixelated_img=pixelated_img,
            char_index=i,
            render_params=render_params,
            char_count=char_count,
            span_bbox=sbbox,
        )
        if not query_feats:
            per_pos_sim.append(0.0)
            continue

        # DB-side feature bank: multivariant (V, D) or single (1, D).
        if has_multivariant and db_all_variants is not None:
            db_bank = db_all_variants[db_idx]  # (V, D)
        else:
            db_bank = stroke_db.features[db_idx : db_idx + 1]  # (1, D)

        # Best cosine similarity over (query_variant, db_variant) pairs.
        best = -1.0
        for qf in query_feats:
            for dv in db_bank:
                sim = _cosine_similarity(qf, dv)
                if sim > best:
                    best = sim
        # If best stayed at its sentinel -1.0 (no usable features), treat
        # as 0 rather than letting -1 flood the log-likelihood.
        if best < -1.0 + 1e-9:
            best = 0.0
        per_pos_sim.append(float(best))

    if not per_pos_sim:
        return empty

    stroke_similarity = float(sum(per_pos_sim) / len(per_pos_sim))
    # Clamp against rounding drift so log-likelihood is always <= 0.
    if stroke_similarity > 1.0:
        stroke_similarity = 1.0
    elif stroke_similarity < -1.0:
        stroke_similarity = -1.0

    log_likelihood = (stroke_similarity - 1.0) / (2.0 * sigma * sigma)

    return {
        "stroke_similarity": stroke_similarity,
        "log_likelihood": float(log_likelihood),
        "feature_dim": feat_dim,
        "n_positions": len(per_pos_sim),
        "per_position_sim": per_pos_sim,
        "noise_sigma": sigma,
    }
