# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import time

import numpy as np
import torch
import torch.nn as nn
from typing import Optional

from .transformer import skeleton_key_from_hyp_tensor, skeleton_key_from_tree


def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def write_postpool_ledger_json(path, payload):
    if path is None:
        return False
    p = str(path).strip()
    if not p or p in ("None", "none", "null"):
        return False
    import os as _os

    _os.makedirs(_os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w", encoding="utf-8") as _lf:
        json.dump(payload, _lf, indent=2, default=str)
    return True


def _pool_rows_from_generations(generations, source):
    rows = []
    for i, trees in enumerate(generations or []):
        if not isinstance(trees, (list, tuple)):
            continue
        for j, tree in enumerate(trees):
            if tree is None:
                continue
            rows.append(
                {
                    "bs_index": int(i),
                    "beam_rank": int(j),
                    "skeleton_key": None,
                    "expression": str(tree),
                    "selected_into_top_beam": True,
                    "decode_ok": True,
                    "source": source,
                }
            )
    return rows


def maybe_persist_armed_non_diversity_boost_ledger(model, generations, source):
    if model is None:
        return False
    path = getattr(model, "diversity_boost_postpool_ledger_path", None)
    if not path:
        return False
    if str(getattr(model, "beam_type", "") or "") == "diversity_boost_restart":
        return False
    rows = _pool_rows_from_generations(generations, source)
    prev = list(getattr(model, "last_postpool_pool_ledger", None) or [])
    all_rows = prev + rows
    model.last_postpool_pool_ledger = all_rows
    model.last_postpool_pool_rows = all_rows
    payload = {
        "pool": all_rows,
        "decode": all_rows,
        "adopt": list(getattr(model, "last_postpool_adopt", []) or []),
        "beam_type": str(getattr(model, "beam_type", "") or ""),
        "source": source,
    }
    sat_stats = getattr(model, "_sat_stats", None)
    if bool(getattr(model, "live_sat_anywhere", False)) and isinstance(
        sat_stats, dict
    ):
        payload.update(sat_stats)
    model.last_postpool_ledger = payload
    try:
        return write_postpool_ledger_json(path, payload)
    except Exception:
        return False


def _unaries(env):
    try:
        return [
            str(u).strip()
            for u in list(getattr(env.generator, "unaries", []) or [])
            if str(u).strip()
        ]
    except Exception:
        return []


def _ops_in_tree(tree, unaries):
    try:
        from reinsympde.cross_round_agreement import unary_ops_from_family
    except Exception:
        return set()
    return unary_ops_from_family(None, str(tree), unaries)


def _resolve_op_ids(env, names):
    out = set()
    try:
        w2id = env.equation_word2id
    except Exception:
        return []
    for name in names or []:
        ns = str(name).strip()
        if not ns:
            continue
        for key in (ns, ns.lower(), ns.upper()):
            tok = w2id.get(str(key))
            if tok is not None:
                out.add(int(tok))
                break
    return sorted(out)


def _binary_head_ids(env, trees):
    try:
        from .transformer import _census_split_top_binary_infix
    except Exception:
        return []
    names = []
    for tree in trees or []:
        split = _census_split_top_binary_infix(str(tree))
        if split:
            _left, op, _right = split
            if op:
                names.append(str(op))
    return _resolve_op_ids(env, names)


def _proxy_aic_b(env, tree, x_arr, y_arr):
    try:
        fn = env.simplifier.tree_to_numexpr_fn(tree)
        y_tilde = np.asarray(fn(x_arr)[:, 0]).reshape(-1)
        y = np.asarray(y_arr, dtype=np.float64).reshape(-1)
        n = min(int(y_tilde.size), int(y.size))
        if n < 1:
            return None
        mse = float(np.mean((y[:n] - y_tilde[:n]) ** 2))
        from reinsympde.term_selection import _count_tree_complexity_k, compute_aic

        k = _count_tree_complexity_k(tree, [], [])
        return float(compute_aic(mse, float(k)))
    except Exception:
        return None


def _ref_y_for_row(ref_y, row_i):
    if ref_y is None:
        return None
    if isinstance(ref_y, (list, tuple)):
        if 0 <= int(row_i) < len(ref_y):
            return ref_y[int(row_i)]
        return None
    return ref_y


def _xy_from_bag(sample):
    if not isinstance(sample, (list, tuple)) or not sample:
        return None, None
    first = sample[0]
    if not (isinstance(first, (list, tuple)) and len(first) == 2):
        return None, None
    xs, ys = [], []
    try:
        for pair in sample:
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                return None, None
            xr = np.asarray(pair[0], dtype=np.float64).reshape(-1)
            yr = np.asarray(pair[1], dtype=np.float64).reshape(-1)
            if xr.size < 1 or yr.size < 1:
                return None, None
            xs.append(xr)
            ys.append(float(yr[0]))
        X = np.stack(xs, axis=0)
        y = np.asarray(ys, dtype=np.float64)
        if X.ndim != 2 or X.size < 1 or int(y.size) != int(X.shape[0]):
            return None, None
        return X, y
    except Exception:
        return None, None


def _chunk_sample(input_chunk, bi):
    if input_chunk is None:
        return None
    try:
        if bi < len(input_chunk):
            return input_chunk[bi]
    except TypeError:
        return None
    return None


def _input_to_x(sample):
    x_bag, _ = _xy_from_bag(sample)
    if x_bag is not None:
        return x_bag
    try:
        arr = np.asarray(sample, dtype=np.float64)
    except Exception:
        return None
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.size < 1:
        return None
    return arr


def _build_sat_stats(
    *,
    sat_share,
    sat_armed,
    scope,
    threshold,
    penalty,
    banned_tokens,
    banned_names,
    best_proxy,
    null_aic,
    pass1_n,
    pass2_n,
    pass2_unary_share,
    pass2_nonunary_n,
):
    return {
        "sat_share": float(sat_share),
        "sat_armed": bool(sat_armed),
        "sat_scope": str(scope or "unary"),
        "sat_threshold": float(threshold),
        "sat_penalty": float(penalty),
        "banned_tokens": [int(t) for t in (banned_tokens or [])],
        "banned_token_names": [str(n) for n in (banned_names or [])],
        "sat_family_best_proxy_aic": best_proxy,
        "null_aic": null_aic,
        "pass1_pool_n": int(pass1_n),
        "pass2_pool_n": int(pass2_n),
        "pass2_unary_share": float(pass2_unary_share),
        "pass2_nonunary_n": int(pass2_nonunary_n),
    }


def _pool_counts(generations, unaries):
    n = 0
    n_unary = 0
    n_non = 0
    for trees in generations or []:
        if not isinstance(trees, (list, tuple)):
            continue
        for tree in trees:
            if tree is None:
                continue
            n += 1
            ops = _ops_in_tree(tree, unaries)
            if ops:
                n_unary += 1
            else:
                n_non += 1
    share = float(n_unary) / float(n) if n else 0.0
    return n, share, n_non


def _armed_merge_pass2_only(model):
    return str(getattr(model, "armed_merge", "keep") or "keep") == "pass2_only"


def _x_rows_from_chunk(input_chunk):
    rows = []
    if input_chunk is None:
        return rows
    try:
        n = len(input_chunk)
    except TypeError:
        return rows
    for bi in range(n):
        bag = _chunk_sample(input_chunk, bi)
        x_bag, _y = _xy_from_bag(bag)
        x_arr = x_bag if x_bag is not None else _input_to_x(bag)
        rows.append(x_arr)
    return rows


def _decode_dump_dict(
    model, encoded, x_len, beam_kwargs, generations, unaries, ref_y, null_aic, input_chunk, n_greedy
):
    n_g = None
    if n_greedy is not None:
        try:
            n_g = [int(v) for v in list(n_greedy)]
        except Exception:
            n_g = None
    return {
        "encoded": encoded.detach().cpu() if hasattr(encoded, "detach") else encoded,
        "x_len": x_len.detach().cpu() if hasattr(x_len, "detach") else x_len,
        "beam_kwargs": dict(beam_kwargs),
        "pass1_expressions": [
            [str(t) for t in (trees or []) if t is not None]
            for trees in (generations or [])
        ],
        "ref_y_b": ref_y,
        "null_aic_b": null_aic,
        "unaries": list(unaries),
        "beam_type": str(getattr(model, "beam_type", "") or ""),
        "ref_x": getattr(model, "ref_x", None),
        "input_x": _x_rows_from_chunk(input_chunk),
        "n_greedy": n_g,
    }


def _maybe_live_sat_redecode(
    model,
    decoder,
    env,
    encoded,
    x_len,
    input_chunk,
    chunk_index0,
    generations,
    n_greedy,
    beam_kwargs,
    select_fn=None,
):
    unaries = _unaries(env)
    threshold = float(getattr(model, "live_sat_share_threshold", 0.9) or 0.9)
    penalty = float(getattr(model, "live_sat_anywhere_penalty", 6.0) or 6.0)
    scope = str(getattr(model, "live_sat_scope", "unary") or "unary")
    null_aic = getattr(model, "null_aic_b", None)
    ref_y = getattr(model, "ref_y_b", None)
    dump_path = getattr(model, "dump_decode_payload", None)
    if not bool(getattr(model, "live_sat_anywhere", False)):
        if dump_path:
            try:
                import os as _os

                _os.makedirs(_os.path.dirname(str(dump_path)) or ".", exist_ok=True)
                torch.save(
                    _decode_dump_dict(
                        model,
                        encoded,
                        x_len,
                        beam_kwargs,
                        generations,
                        unaries,
                        ref_y,
                        null_aic,
                        input_chunk,
                        n_greedy,
                    ),
                    str(dump_path),
                )
            except Exception:
                pass
        model._sat_stats = None
        return generations

    pass1_n, sat_share, _pass1_non = _pool_counts(generations, unaries)
    observed = set()
    unary_trees = []
    for trees in generations or []:
        if not isinstance(trees, (list, tuple)):
            continue
        for tree in trees:
            if tree is None:
                continue
            ops = _ops_in_tree(tree, unaries)
            if ops:
                observed.update(ops)
                unary_trees.append(tree)

    if dump_path:
        try:
            import os as _os

            _os.makedirs(_os.path.dirname(str(dump_path)) or ".", exist_ok=True)
            torch.save(
                _decode_dump_dict(
                    model,
                    encoded,
                    x_len,
                    beam_kwargs,
                    generations,
                    unaries,
                    ref_y,
                    null_aic,
                    input_chunk,
                    n_greedy,
                ),
                str(dump_path),
            )
        except Exception:
            pass

    sat_armed = False
    banned_ids = []
    banned_names = []
    best_proxy = None
    if sat_share >= threshold and observed and null_aic is not None:
        proxies = []
        for bi, trees in enumerate(generations or []):
            if not isinstance(trees, (list, tuple)):
                continue
            bag = _chunk_sample(input_chunk, bi)
            x_bag, y_bag = _xy_from_bag(bag)
            x_arr = x_bag if x_bag is not None else _input_to_x(bag)
            y_arr = _ref_y_for_row(ref_y, int(chunk_index0) + int(bi))
            if y_arr is None:
                y_arr = y_bag
            if x_arr is None or y_arr is None:
                continue
            for tree in trees:
                if tree is None:
                    continue
                if not _ops_in_tree(tree, unaries):
                    continue
                aic = _proxy_aic_b(env, tree, x_arr, y_arr)
                if aic is not None and np.isfinite(aic):
                    proxies.append(float(aic))
        if proxies:
            best_proxy = min(proxies)
            if best_proxy >= float(null_aic):
                banned_names = sorted(observed)
                banned_ids = _resolve_op_ids(env, banned_names)
                if scope == "unary_binary_head":
                    extra = _binary_head_ids(env, unary_trees)
                    banned_ids = sorted(set(banned_ids) | set(extra))
                if banned_ids:
                    sat_armed = True

    if sat_armed:
        kw = dict(beam_kwargs)
        kw["diversity_boost_tokens_anywhere"] = set(int(t) for t in banned_ids)
        kw["diversity_boost_anywhere_penalty"] = float(penalty)
        _, _, search_generations = decoder.generate_beam(
            encoded,
            x_len,
            **kw,
        )
        bs = int(x_len.size(0)) if hasattr(x_len, "size") else len(generations)
        drop_p1 = _armed_merge_pass2_only(model)
        if select_fn is not None:
            for i in range(bs):
                selected = select_fn(search_generations[i])
                if drop_p1:
                    g = list(selected)
                else:
                    g = list(generations[i][: int(n_greedy[i])])
                    g.extend(selected)
                generations[i] = g
        else:
            parsed = [
                sorted(
                    [hyp for hyp in search_generations[i].hyp],
                    key=lambda s: s[0],
                    reverse=True,
                )
                for i in range(bs)
            ]
            parsed = [
                list(
                    filter(
                        lambda x: x is not None,
                        [
                            env.idx_to_infix(
                                hyp.cpu().tolist()[1:],
                                is_float=False,
                                str_array=False,
                            )
                            for (_, hyp) in parsed[i]
                        ],
                    )
                )
                for i in range(bs)
            ]
            for i in range(bs):
                if drop_p1:
                    g = list(parsed[i])
                else:
                    g = list(generations[i][: int(n_greedy[i])])
                    g.extend(parsed[i])
                generations[i] = g

    pass2_n, pass2_unary_share, pass2_nonunary_n = _pool_counts(
        generations, unaries
    )
    model._sat_stats = _build_sat_stats(
        sat_share=sat_share,
        sat_armed=sat_armed,
        scope=scope,
        threshold=threshold,
        penalty=penalty,
        banned_tokens=banned_ids,
        banned_names=banned_names,
        best_proxy=best_proxy,
        null_aic=null_aic,
        pass1_n=pass1_n,
        pass2_n=pass2_n,
        pass2_unary_share=pass2_unary_share,
        pass2_nonunary_n=pass2_nonunary_n,
    )
    return generations


def _skeleton_key_from_tree(env, tree) -> Optional[str]:
    return skeleton_key_from_tree(env, tree)


def _select_skeleton_diverse_hyps(
    env,
    scored_hyps,
    beam_size: int,
    max_per_skeleton: int,
):
    ordered = sorted(scored_hyps, key=lambda item: item[0], reverse=True)
    selected_trees = []
    skeleton_counts = {}
    deferred = []

    for rank, (score, hyp) in enumerate(ordered):
        try:
            tokens = hyp.cpu().tolist() if hasattr(hyp, "cpu") else list(hyp)
            tree = env.idx_to_infix(
                tokens[1:], is_float=False, str_array=False
            )
        except Exception:
            tree = None
        if tree is None:
            key = "__invalid_{}".format(rank)
        else:
            key = _skeleton_key_from_tree(env, tree)
            if key is None:
                key = "__invalid_{}".format(rank)

        count = skeleton_counts.get(key, 0)
        if count < max_per_skeleton and len(selected_trees) < beam_size:
            selected_trees.append(tree)
            skeleton_counts[key] = count + 1
        else:
            deferred.append(tree)

    for tree in deferred:
        if len(selected_trees) >= beam_size:
            break
        if tree is not None:
            selected_trees.append(tree)

    return [t for t in selected_trees if t is not None]


class ModelWrapper(nn.Module):

    def __init__(
        self,
        env=None,
        embedder=None,
        encoder=None,
        decoder=None,
        beam_type="search",
        beam_length_penalty=1,
        beam_size=1,
        beam_early_stopping=True,
        max_generated_output_len=200,
        beam_temperature=1.0,
        greedy_only_decode=False,
        num_beam_groups=1,
        diversity_penalty=0.0,
        skeleton_oversample: int = 1,
        max_per_skeleton: int = 1,
        diversity_boost_rounds: int = 4,
        diversity_boost_first_token_penalty: float = 5.0,
        diversity_boost_pool_target: int = 8,
        diversity_boost_initial_skeletons=None,
        diversity_boost_initial_first_tokens=None,
        diversity_boost_initial_tokens_anywhere=None,
        diversity_boost_anywhere_penalty: float = 6.0,
        diversity_boost_score_noise_std=None,
        diversity_boost_noise_seed=None,
        diversity_boost_max_per_skeleton: int = 0,
        diversity_boost_family_mode=None,
        diversity_boost_family_ban_top_m: int = 1,
        diversity_boost_max_banned_families: int = 8,
        diversity_boost_anywhere_token_growth: bool = False,
        diversity_boost_stagnation_diversity_escalate=None,
        diversity_boost_family_ban_protect_mul: bool = False,
        diversity_boost_family_ban_protect_mul_mode: str = "legacy",
    ):
        super().__init__()

        self.env = env
        self.embedder = embedder
        self.encoder = encoder
        self.decoder = decoder
        self.beam_type = beam_type
        self.beam_early_stopping = beam_early_stopping
        self.max_generated_output_len = max_generated_output_len
        self.beam_size = beam_size
        self.beam_length_penalty = beam_length_penalty
        self.beam_temperature = beam_temperature
        self.greedy_only_decode = greedy_only_decode
        self.num_beam_groups = int(num_beam_groups)
        self.diversity_penalty = float(diversity_penalty)
        self.skeleton_oversample = int(skeleton_oversample)
        self.max_per_skeleton = int(max_per_skeleton)
        self.diversity_boost_rounds = int(diversity_boost_rounds)
        self.diversity_boost_first_token_penalty = float(diversity_boost_first_token_penalty)
        self.diversity_boost_pool_target = int(diversity_boost_pool_target)
        self.diversity_boost_initial_skeletons = diversity_boost_initial_skeletons
        self.diversity_boost_initial_first_tokens = diversity_boost_initial_first_tokens
        self.diversity_boost_initial_tokens_anywhere = diversity_boost_initial_tokens_anywhere
        self.diversity_boost_anywhere_penalty = float(diversity_boost_anywhere_penalty)
        self.diversity_boost_score_noise_std = diversity_boost_score_noise_std
        self.diversity_boost_noise_seed = diversity_boost_noise_seed
        self.diversity_boost_max_per_skeleton = int(diversity_boost_max_per_skeleton)
        self.diversity_boost_family_mode = diversity_boost_family_mode
        self.diversity_boost_family_ban_top_m = int(diversity_boost_family_ban_top_m)
        self.diversity_boost_max_banned_families = int(diversity_boost_max_banned_families)
        self.diversity_boost_anywhere_token_growth = bool(diversity_boost_anywhere_token_growth)
        self.diversity_boost_stagnation_diversity_escalate = (
            diversity_boost_stagnation_diversity_escalate
        )
        self.diversity_boost_family_ban_protect_mul = bool(diversity_boost_family_ban_protect_mul)
        self.diversity_boost_family_ban_protect_mul_mode = str(
            diversity_boost_family_ban_protect_mul_mode or "legacy"
        )
        self.live_sat_anywhere = False
        self.live_sat_share_threshold = 0.9
        self.live_sat_anywhere_penalty = 6.0
        self.live_sat_scope = "unary"
        self.null_aic_b = None
        self.ref_y_b = None
        self.dump_decode_payload = None
        self._sat_stats = None
        self.device = next(self.embedder.parameters()).device

    @torch.no_grad()
    def forward(
        self, input,
    ):


        env = self.env
        embedder, encoder, decoder = self.embedder, self.encoder, self.decoder

        B, T = len(input), max([len(xi) for xi in input])
        outputs = []
        deadline_ts = getattr(self, "decode_deadline_ts", None)
        self.decode_deadline_fired = False

        effective_beam = self.beam_size
        if self.beam_type == "skeleton_diverse":
            oversample = int(getattr(self, "skeleton_oversample", 1))
            effective_beam = int(self.beam_size) * max(1, oversample)

        chunk_size = min(
            int(10000 / T),
            int(100000 / max(1, effective_beam) / self.max_generated_output_len),
        )
        chunk_size = max(1, int(chunk_size))
        debug_diversity_boost = self.beam_type == "diversity_boost_restart"
        if debug_diversity_boost:
            chunk_size = min(chunk_size, 4)
        n_chunks = int(np.ceil(B / float(chunk_size))) if B > 0 else 0
        if debug_diversity_boost:
            init_skel = getattr(self, "diversity_boost_initial_skeletons", None)
            init_tok = getattr(self, "diversity_boost_initial_first_tokens", None)
            print(
                f"[sr-debug] model_wrapper decode: B={B} T={T} "
                f"beam={self.beam_size} max_len={self.max_generated_output_len} "
                f"chunk_size={chunk_size} n_chunks={n_chunks} "
                f"init_skel_len="
                f"{None if init_skel is None else len(init_skel)} "
                f"init_tok_len="
                f"{None if init_tok is None else len(init_tok)}",
                flush=True,
            )

        for chunk_i, chunk in enumerate(
            chunks(np.arange(B), chunk_size)
        ):
            if (
                int(chunk_i) > 0
                and deadline_ts is not None
                and time.time() >= float(deadline_ts)
            ):
                self.decode_deadline_fired = True
                remaining = int(B) - len(outputs)
                if remaining > 0:
                    outputs.extend([[] for _ in range(remaining)])
                break
            t_chunk0 = time.time()
            if debug_diversity_boost:
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                print(
                    f"[sr-debug] chunk {chunk_i + 1}/{n_chunks} "
                    f"ids=[{int(chunk[0])}..{int(chunk[-1])}] "
                    f"bs={len(chunk)} start",
                    flush=True,
                )
            input_chunk = [input[idx] for idx in chunk]
            chunk_index0 = int(chunk[0])
            x, x_len = embedder(input_chunk)
            encoded = encoder("fwd", x=x, lengths=x_len, causal=False).transpose(0, 1)
            bs = encoded.shape[0]

            if self.beam_type == "diversity_boost_restart":
                generations = [[] for _ in range(bs)]
            else:
                generations, _ = decoder.generate(
                    encoded,
                    x_len,
                    sample_temperature=None,
                    max_len=self.max_generated_output_len,
                )

                generations = generations.unsqueeze(-1).view(generations.shape[0], bs, 1)
                generations = generations.transpose(0, 1).transpose(1, 2).cpu().tolist()
                generations = [
                    list(
                        filter(
                            lambda x: x is not None,
                            [
                                env.idx_to_infix(hyp[1:-1], is_float=False, str_array=False)
                                for hyp in generations[i]
                            ],
                        )
                    )
                    for i in range(bs)
                ]

            n_greedy = [len(generations[i]) for i in range(bs)]

            if self.greedy_only_decode and self.beam_size <= 1:
                if self.beam_type == "diversity_boost_restart":
                    pass
                else:
                    maybe_persist_armed_non_diversity_boost_ledger(
                        self, generations, source="greedy"
                    )
                    outputs.extend(generations)
                    continue

            if self.beam_type == "search":
                _, _, search_generations = decoder.generate_beam(
                    encoded,
                    x_len,
                    beam_size=self.beam_size,
                    length_penalty=self.beam_length_penalty,
                    max_len=self.max_generated_output_len,
                    early_stopping=self.beam_early_stopping,
                )
                search_generations = [
                    sorted(
                        [hyp for hyp in search_generations[i].hyp],
                        key=lambda s: s[0],
                        reverse=True,
                    )
                    for i in range(bs)
                ]
                search_generations = [
                    list(
                        filter(
                            lambda x: x is not None,
                            [
                                env.idx_to_infix(
                                    hyp.cpu().tolist()[1:],
                                    is_float=False,
                                    str_array=False,
                                )
                                for (_, hyp) in search_generations[i]
                            ],
                        )
                    )
                    for i in range(bs)
                ]
                for i in range(bs):
                    generations[i].extend(search_generations[i])
                _maybe_live_sat_redecode(
                    self,
                    decoder,
                    env,
                    encoded,
                    x_len,
                    input_chunk,
                    chunk_index0,
                    generations,
                    n_greedy,
                    {
                        "beam_size": self.beam_size,
                        "length_penalty": self.beam_length_penalty,
                        "max_len": self.max_generated_output_len,
                        "early_stopping": self.beam_early_stopping,
                    },
                )

            elif self.beam_type == "diverse_search":
                num_beam_groups = int(getattr(self, "num_beam_groups", 1))
                diversity_penalty = float(getattr(self, "diversity_penalty", 0.0))
                if num_beam_groups < 2:
                    raise ValueError(
                        "diverse_search requires num_beam_groups >= 2 "
                        "(got {})".format(num_beam_groups)
                    )
                if self.beam_size % num_beam_groups != 0:
                    raise ValueError(
                        "beam_size ({}) must be divisible by "
                        "num_beam_groups ({})".format(self.beam_size, num_beam_groups)
                    )
                _, _, search_generations = decoder.generate_diverse_beam(
                    encoded,
                    x_len,
                    beam_size=self.beam_size,
                    length_penalty=self.beam_length_penalty,
                    max_len=self.max_generated_output_len,
                    early_stopping=False,
                    num_beam_groups=num_beam_groups,
                    diversity_penalty=diversity_penalty,
                )
                search_generations = [
                    sorted(
                        [hyp for hyp in search_generations[i].hyp],
                        key=lambda s: s[0],
                        reverse=True,
                    )
                    for i in range(bs)
                ]
                search_generations = [
                    list(
                        filter(
                            lambda x: x is not None,
                            [
                                env.idx_to_infix(
                                    hyp.cpu().tolist()[1:],
                                    is_float=False,
                                    str_array=False,
                                )
                                for (_, hyp) in search_generations[i]
                            ],
                        )
                    )
                    for i in range(bs)
                ]
                for i in range(bs):
                    generations[i].extend(search_generations[i])

            elif self.beam_type == "skeleton_search":
                max_per_skeleton = int(getattr(self, "max_per_skeleton", 1))
                if max_per_skeleton < 1:
                    raise ValueError(
                        "skeleton_search requires max_per_skeleton >= 1 "
                        "(got {})".format(max_per_skeleton)
                    )
                _, _, search_generations = decoder.generate_beam(
                    encoded,
                    x_len,
                    beam_size=self.beam_size,
                    length_penalty=self.beam_length_penalty,
                    max_len=self.max_generated_output_len,
                    early_stopping=False,
                    env=env,
                    max_per_skeleton=max_per_skeleton,
                )
                search_generations = [
                    sorted(
                        [hyp for hyp in search_generations[i].hyp],
                        key=lambda s: s[0],
                        reverse=True,
                    )
                    for i in range(bs)
                ]
                search_generations = [
                    list(
                        filter(
                            lambda x: x is not None,
                            [
                                env.idx_to_infix(
                                    hyp.cpu().tolist()[1:],
                                    is_float=False,
                                    str_array=False,
                                )
                                for (_, hyp) in search_generations[i]
                            ],
                        )
                    )
                    for i in range(bs)
                ]
                for i in range(bs):
                    generations[i].extend(search_generations[i])

            elif self.beam_type == "skeleton_diverse":
                skeleton_oversample = int(getattr(self, "skeleton_oversample", 1))
                max_per_skeleton = int(getattr(self, "max_per_skeleton", 1))
                if skeleton_oversample < 1:
                    raise ValueError(
                        "skeleton_diverse requires skeleton_oversample >= 1 "
                        "(got {})".format(skeleton_oversample)
                    )
                if max_per_skeleton < 1:
                    raise ValueError(
                        "skeleton_diverse requires max_per_skeleton >= 1 "
                        "(got {})".format(max_per_skeleton)
                    )
                internal_beam = int(self.beam_size) * skeleton_oversample
                _, _, search_generations = decoder.generate_beam(
                    encoded,
                    x_len,
                    beam_size=internal_beam,
                    length_penalty=self.beam_length_penalty,
                    max_len=self.max_generated_output_len,
                    early_stopping=False,
                )
                for i in range(bs):
                    scored = list(search_generations[i].hyp)
                    selected = _select_skeleton_diverse_hyps(
                        env,
                        scored,
                        beam_size=int(self.beam_size),
                        max_per_skeleton=max_per_skeleton,
                    )
                    generations[i].extend(selected)
                _maybe_live_sat_redecode(
                    self,
                    decoder,
                    env,
                    encoded,
                    x_len,
                    input_chunk,
                    chunk_index0,
                    generations,
                    n_greedy,
                    {
                        "beam_size": internal_beam,
                        "length_penalty": self.beam_length_penalty,
                        "max_len": self.max_generated_output_len,
                        "early_stopping": False,
                    },
                    select_fn=lambda scored_holder, _env=env, _mps=max_per_skeleton: _select_skeleton_diverse_hyps(
                        _env,
                        list(scored_holder.hyp),
                        beam_size=int(self.beam_size),
                        max_per_skeleton=_mps,
                    ),
                )

            elif self.beam_type == "diversity_boost_restart":
                diversity_boost_rounds = int(getattr(self, "diversity_boost_rounds", 4))
                diversity_boost_first_token_penalty = float(
                    getattr(self, "diversity_boost_first_token_penalty", 5.0)
                )
                diversity_boost_pool_target = int(getattr(self, "diversity_boost_pool_target", 8))
                diversity_boost_max_per_skeleton = int(
                    getattr(self, "diversity_boost_max_per_skeleton", 0)
                )
                initial_skel = getattr(self, "diversity_boost_initial_skeletons", None)
                initial_tok = getattr(self, "diversity_boost_initial_first_tokens", None)
                initial_anywhere = getattr(
                    self, "diversity_boost_initial_tokens_anywhere", None
                )
                initial_banned_fams = getattr(
                    self, "diversity_boost_initial_banned_families", None
                )
                diversity_boost_anywhere_penalty = float(
                    getattr(self, "diversity_boost_anywhere_penalty", 6.0)
                )
                score_noise_std = getattr(self, "diversity_boost_score_noise_std", None)
                noise_seed = getattr(self, "diversity_boost_noise_seed", None)
                family_mode = getattr(self, "diversity_boost_family_mode", None)
                family_ban_top_m = int(getattr(self, "diversity_boost_family_ban_top_m", 1))
                max_banned_families = int(
                    getattr(self, "diversity_boost_max_banned_families", 8)
                )
                anywhere_token_growth = bool(
                    getattr(self, "diversity_boost_anywhere_token_growth", False)
                )
                stagnation_diversity_escalate = getattr(
                    self, "diversity_boost_stagnation_diversity_escalate", None
                )
                stagnation_exit_patience = getattr(
                    self, "diversity_boost_stagnation_exit_patience", None
                )
                family_ban_protect_mul = bool(
                    getattr(self, "diversity_boost_family_ban_protect_mul", False)
                )
                family_ban_protect_mul_mode = str(
                    getattr(self, "diversity_boost_family_ban_protect_mul_mode", "legacy")
                    or "legacy"
                )
                candidate_census = bool(
                    getattr(self, "diversity_boost_candidate_census", False)
                )
                census_top_k = int(
                    getattr(self, "diversity_boost_census_top_k", 32) or 32
                )
                census_term_names = getattr(
                    self, "diversity_boost_census_term_names", None
                )
                _postpool_ledger_path = getattr(
                    self, "diversity_boost_postpool_ledger_path", None
                )
                _do_postpool_ledger = bool(_postpool_ledger_path) or bool(
                    getattr(self, "census_sibling_refit", False)
                )
                chunk_idx = [int(i) for i in chunk]
                if isinstance(initial_skel, (list, tuple)) and len(initial_skel) == B:
                    initial_skel = [initial_skel[i] for i in chunk_idx]
                elif initial_skel is not None and isinstance(initial_skel, (list, tuple)):
                    print(
                        f"[sr-debug] WARN diversity_boost init_skel len={len(initial_skel)} "
                        f"!= B={B}; chunk bs={bs} (will not per-slice)",
                        flush=True,
                    )
                if isinstance(initial_tok, (list, tuple)) and len(initial_tok) == B:
                    initial_tok = [initial_tok[i] for i in chunk_idx]
                elif initial_tok is not None and isinstance(initial_tok, (list, tuple)):
                    print(
                        f"[sr-debug] WARN diversity_boost init_tok len={len(initial_tok)} "
                        f"!= B={B}; chunk bs={bs} (will not per-slice)",
                        flush=True,
                    )
                if (
                    isinstance(initial_anywhere, (list, tuple))
                    and len(initial_anywhere) == B
                ):
                    initial_anywhere = [initial_anywhere[i] for i in chunk_idx]
                elif initial_anywhere is not None and isinstance(
                    initial_anywhere, (list, tuple)
                ):
                    print(
                        f"[sr-debug] WARN diversity_boost init_anywhere len="
                        f"{len(initial_anywhere)} != B={B}; chunk bs={bs} "
                        f"(will not per-slice)",
                        flush=True,
                    )
                if (
                    isinstance(initial_banned_fams, (list, tuple))
                    and len(initial_banned_fams) == B
                ):
                    initial_banned_fams = [
                        initial_banned_fams[i] for i in chunk_idx
                    ]
                elif initial_banned_fams is not None and isinstance(
                    initial_banned_fams, (list, tuple)
                ):
                    print(
                        f"[sr-debug] WARN diversity_boost init_banned_fams len="
                        f"{len(initial_banned_fams)} != B={B}; chunk bs={bs} "
                        f"(will not per-slice)",
                        flush=True,
                    )
                if diversity_boost_rounds < 1:
                    raise ValueError(
                        "diversity_boost_restart requires diversity_boost_rounds >= 1 "
                        "(got {})".format(diversity_boost_rounds)
                    )
                print(
                    f"[sr-debug] chunk {chunk_i + 1}/{n_chunks} "
                    f"diversity_boost_restart begin: bs={bs} beam={self.beam_size} "
                    f"rounds={diversity_boost_rounds} pool_target={diversity_boost_pool_target} "
                    f"max_len={self.max_generated_output_len}",
                    flush=True,
                )
                t_tab0 = time.time()
                selected_by_bs, _diags_by_bs = decoder.run_diversity_boost_restart_beam(
                    encoded,
                    x_len,
                    beam_size=self.beam_size,
                    length_penalty=self.beam_length_penalty,
                    max_len=self.max_generated_output_len,
                    env=env,
                    diversity_boost_rounds=diversity_boost_rounds,
                    diversity_boost_first_token_penalty=diversity_boost_first_token_penalty,
                    diversity_boost_pool_target=diversity_boost_pool_target,
                    initial_diversity_boost_skeletons=initial_skel,
                    initial_diversity_boost_first_tokens=initial_tok,
                    initial_diversity_boost_tokens_anywhere=initial_anywhere,
                    initial_banned_families=initial_banned_fams,
                    diversity_boost_anywhere_penalty=diversity_boost_anywhere_penalty,
                    score_noise_std=score_noise_std,
                    noise_seed=noise_seed,
                    max_per_skeleton=(
                        diversity_boost_max_per_skeleton
                        if diversity_boost_max_per_skeleton > 0
                        else None
                    ),
                    deadline_ts=deadline_ts,
                    family_mode=family_mode,
                    family_ban_top_m=family_ban_top_m,
                    max_banned_families=max_banned_families,
                    anywhere_token_growth=anywhere_token_growth,
                    stagnation_diversity_escalate=stagnation_diversity_escalate,
                    family_ban_protect_mul=family_ban_protect_mul,
                    family_ban_protect_mul_mode=family_ban_protect_mul_mode,
                    stagnation_exit_patience=stagnation_exit_patience,
                    candidate_census=candidate_census,
                    census_top_k=census_top_k,
                    census_term_names=census_term_names,
                    postpool_ledger=_do_postpool_ledger,
                )
                try:
                    for _diags in (_diags_by_bs or []):
                        for _d in (_diags or []):
                            if (
                                isinstance(_d, dict)
                                and _d.get("interrupted") == "deadline"
                            ):
                                self.decode_deadline_fired = True
                                break
                        if self.decode_deadline_fired:
                            break
                except Exception:
                    pass
                try:
                    _emit = []
                    _pool_ledger_all = []
                    for _diags in (_diags_by_bs or []):
                        for _d in (_diags or []):
                            if not isinstance(_d, dict):
                                continue
                            if "postpool_pool_ledger" in _d:
                                _pool_ledger_all.extend(
                                    list(_d.get("postpool_pool_ledger") or [])
                                )
                                continue
                            _row = {
                                "round": _d.get("round"),
                                "score_noise_std_used": _d.get(
                                    "score_noise_std_used"
                                ),
                                "families_banned": list(
                                    _d.get("families_banned") or []
                                )[:12],
                                "families_banned_count": _d.get(
                                    "families_banned_count"
                                ),
                            }
                            if "candidate_census" in _d:
                                _row["candidate_census"] = list(
                                    _d.get("candidate_census") or []
                                )
                                _row["candidate_census_truncated"] = bool(
                                    _d.get("candidate_census_truncated")
                                )
                                _row["candidate_census_n_finished"] = _d.get(
                                    "candidate_census_n_finished"
                                )
                                _row["n_invalid_finished"] = _d.get(
                                    "n_invalid_finished"
                                )
                                _row["pool_unique"] = _d.get("pool_unique")
                                if "census_term_names" in _d:
                                    _row["census_term_names"] = list(
                                        _d.get("census_term_names") or []
                                    )
                            _emit.append(_row)
                    if _pool_ledger_all:
                        _emit.append(
                            {
                                "round": -1,
                                "postpool_pool_ledger": list(_pool_ledger_all),
                            }
                        )
                    self.last_diversity_boost_diagnostics = _emit
                    self.last_postpool_pool_ledger = list(_pool_ledger_all)
                    self.last_postpool_pool_rows = list(_pool_ledger_all)
                    if _emit:
                        print(
                            "[sr-diversity_boost-diag] " + json.dumps(_emit, default=str),
                            flush=True,
                        )
                except Exception:
                    pass
                print(
                    f"[sr-debug] chunk {chunk_i + 1}/{n_chunks} "
                    f"diversity_boost_restart done in {time.time() - t_tab0:.3f}s",
                    flush=True,
                )
                _decode_ledger_rows = []
                for i in range(bs):
                    selected = selected_by_bs[i] if i < len(selected_by_bs) else []
                    trees = []
                    for _sel_i, (_score, hyp) in enumerate(selected):
                        _tree = None
                        _fail = None
                        try:
                            _tree = env.idx_to_infix(
                                hyp.cpu().tolist()[1:],
                                is_float=False,
                                str_array=False,
                            )
                        except Exception as _dec_ex:
                            _fail = str(_dec_ex)
                        if _tree is not None:
                            trees.append(_tree)
                        if _do_postpool_ledger:
                            _sk = None
                            try:
                                _sk = skeleton_key_from_hyp_tensor(
                                    env, hyp, decoder.eos_index
                                )
                            except Exception:
                                _sk = None
                            _decode_ledger_rows.append(
                                {
                                    "bs_index": int(i),
                                    "beam_rank": int(_sel_i),
                                    "score": float(_score),
                                    "skeleton_key": _sk,
                                    "selected_into_top_beam": True,
                                    "decode_ok": bool(_tree is not None),
                                    "decode_fail_reason": _fail,
                                    "expression": (
                                        str(_tree) if _tree is not None else None
                                    ),
                                }
                            )
                    generations[i].extend(trees)
                if _do_postpool_ledger:
                    try:
                        _payload = {
                            "pool": list(
                                getattr(self, "last_postpool_pool_ledger", [])
                                or []
                            ),
                            "decode": list(_decode_ledger_rows),
                            "adopt": list(
                                getattr(self, "last_postpool_adopt", []) or []
                            ),
                        }
                        self.last_postpool_ledger = _payload
                        write_postpool_ledger_json(
                            _postpool_ledger_path, _payload
                        )
                    except Exception:
                        pass

            elif self.beam_type == "sampling":
                num_samples = self.beam_size
                encoded = (
                    encoded.unsqueeze(1)
                    .expand((bs, num_samples) + encoded.shape[1:])
                    .contiguous()
                    .view((bs * num_samples,) + encoded.shape[1:])
                )
                x_len = x_len.unsqueeze(1).expand(bs, num_samples).contiguous().view(-1)
                sampling_generations, _ = decoder.generate(
                    encoded,
                    x_len,
                    sample_temperature=self.beam_temperature,
                    max_len=self.max_generated_output_len,
                )
                sampling_generations = sampling_generations.unsqueeze(-1).view(
                    sampling_generations.shape[0], bs, num_samples
                )
                sampling_generations = (
                    sampling_generations.transpose(0, 1).transpose(1, 2).cpu().tolist()
                )
                sampling_generations = [
                    list(
                        filter(
                            lambda x: x is not None,
                            [
                                env.idx_to_infix(
                                    hyp[1:-1], is_float=False, str_array=False
                                )
                                for hyp in sampling_generations[i]
                            ],
                        )
                    )
                    for i in range(bs)
                ]
                for i in range(bs):
                    generations[i].extend(sampling_generations[i])
            else:
                raise NotImplementedError
            maybe_persist_armed_non_diversity_boost_ledger(
                self, generations, source=str(self.beam_type or "decode")
            )
            outputs.extend(generations)
            if debug_diversity_boost:
                print(
                    f"[sr-debug] chunk {chunk_i + 1}/{n_chunks} "
                    f"complete in {time.time() - t_chunk0:.3f}s "
                    f"(outputs={len(outputs)}/{B})",
                    flush=True,
                )
        return outputs
