# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from logging import getLogger
import math
import itertools
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


N_MAX_POSITIONS = 4096


logger = getLogger()


def Embedding(num_embeddings, embedding_dim, padding_idx=None):
    m = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)
    nn.init.normal_(m.weight, mean=0, std=embedding_dim ** -0.5)
    if padding_idx is not None:
        nn.init.constant_(m.weight[padding_idx], 0)
    return m


def create_sinusoidal_embeddings(n_pos, dim, out):
    position_enc = np.array(
        [
            [pos / np.power(10000, 2 * (j // 2) / dim) for j in range(dim)]
            for pos in range(n_pos)
        ]
    )
    out.detach_()
    out.requires_grad = False
    out[:, 0::2] = torch.FloatTensor(np.sin(position_enc[:, 0::2]))
    out[:, 1::2] = torch.FloatTensor(np.cos(position_enc[:, 1::2]))


def get_masks(slen, lengths, causal):
    assert lengths.max().item() <= slen
    bs = lengths.size(0)
    alen = torch.arange(slen, dtype=torch.long, device=lengths.device)
    mask = alen < lengths[:, None]

    if causal:
        attn_mask = alen[None, None, :].repeat(bs, slen, 1) <= alen[None, :, None]
    else:
        attn_mask = mask

    assert mask.size() == (bs, slen)
    assert causal is False or attn_mask.size() == (bs, slen, slen)

    return mask, attn_mask


class MultiHeadAttention(nn.Module):

    NEW_ID = itertools.count()

    def __init__(self, n_heads, dim, src_dim, dropout, normalized_attention):
        super().__init__()
        self.layer_id = next(MultiHeadAttention.NEW_ID)
        self.dim = dim
        self.src_dim = src_dim
        self.n_heads = n_heads
        self.dropout = dropout
        self.normalized_attention = normalized_attention
        assert self.dim % self.n_heads == 0

        self.q_lin = nn.Linear(dim, dim)
        self.k_lin = nn.Linear(src_dim, dim)
        self.v_lin = nn.Linear(src_dim, dim)
        self.out_lin = nn.Linear(dim, dim)
        if self.normalized_attention:
            self.attention_scale = nn.Parameter(
                torch.tensor(1.0 / math.sqrt(dim // n_heads))
            )

    def forward(self, input, mask=None, kv=None, use_cache=False):
        assert not (use_cache and self.cache is None)
        bs, qlen, dim = input.size()
        if kv is None:
            klen = qlen if not use_cache else self.cache["slen"] + qlen
        else:
            klen = kv.size(1)
        assert dim == self.dim, "Dimensions do not match: %s input vs %s configured" % (
            dim,
            self.dim,
        )
        n_heads = self.n_heads
        dim_per_head = dim // n_heads

        def shape(x):
            return x.view(bs, -1, self.n_heads, dim_per_head).transpose(1, 2)

        def unshape(x):
            return (
                x.transpose(1, 2).contiguous().view(bs, -1, self.n_heads * dim_per_head)
            )

        q = shape(self.q_lin(input))
        if kv is None:
            k = shape(self.k_lin(input))
            v = shape(self.v_lin(input))
        elif not use_cache or self.layer_id not in self.cache:
            k = v = kv
            k = shape(self.k_lin(k))
            v = shape(self.v_lin(v))

        if use_cache:
            if self.layer_id in self.cache:
                if kv is None:
                    k_, v_ = self.cache[self.layer_id]
                    k = torch.cat([k_, k], dim=2)
                    v = torch.cat([v_, v], dim=2)
                else:
                    k, v = self.cache[self.layer_id]
            self.cache[self.layer_id] = (k, v)
        if self.normalized_attention:
            q = F.normalize(q, p=2, dim=-1)
            k = F.normalize(k, p=2, dim=-1)
            q = q * self.attention_scale
        else:
            q = q / math.sqrt(dim_per_head)

        scores = torch.matmul(q, k.transpose(2, 3))

        if mask is not None:
            mask_reshape = (bs, 1, qlen, klen) if mask.dim() == 3 else (bs, 1, 1, klen)
            mask = (
                (mask == 0).view(mask_reshape).expand_as(scores)
            )
            scores.masked_fill_(mask, -float("inf"))

        weights = F.softmax(scores.float(), dim=-1).type_as(
            scores
        )
        weights = F.dropout(
            weights, p=self.dropout, training=self.training
        )
        context = torch.matmul(weights, v)
        context = unshape(context)

        if TransformerModel.STORE_OUTPUTS and not self.training:
            self.outputs = weights.detach().cpu()

        return self.out_lin(context)


class TransformerFFN(nn.Module):
    def __init__(self, in_dim, dim_hidden, out_dim, hidden_layers, dropout):
        super().__init__()
        self.dropout = dropout
        self.hidden_layers = hidden_layers
        self.midlin = nn.ModuleList()
        self.lin1 = nn.Linear(in_dim, dim_hidden)
        for i in range(1, self.hidden_layers):
            self.midlin.append(nn.Linear(dim_hidden, dim_hidden))
        self.lin2 = nn.Linear(dim_hidden, out_dim)

    def forward(self, input):
        x = self.lin1(input)
        x = F.relu(x)
        for mlin in self.midlin:
            x = mlin(x)
            x = F.relu(x)
        x = self.lin2(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class TransformerModel(nn.Module):

    STORE_OUTPUTS = True

    def __init__(
        self,
        params,
        id2word,
        is_encoder,
        with_output,
        use_prior_embeddings,
        positional_embeddings,
    ):
        super().__init__()

        self.dtype = torch.half if params.fp16 else torch.float
        self.is_encoder = is_encoder
        self.is_decoder = not is_encoder
        self.with_output = with_output

        self.apex = params.nvidia_apex


        self.id2word = id2word
        self.word2id = {s: i for i, s in self.id2word.items()}
        self.eos_index = self.word2id["<EOS>"]
        self.pad_index = self.word2id["<PAD>"]

        self.n_words = len(self.id2word)
        assert len(self.id2word) == self.n_words

        self.dim = (
            params.enc_emb_dim if is_encoder else params.dec_emb_dim
        )
        self.src_dim = params.enc_emb_dim
        self.hidden_dim = self.dim * 4
        self.n_hidden_layers = (
            params.n_enc_hidden_layers if is_encoder else params.n_dec_hidden_layers
        )
        self.n_heads = (
            params.n_enc_heads if is_encoder else params.n_dec_heads
        )
        self.n_layers = params.n_enc_layers if is_encoder else params.n_dec_layers
        self.dropout = params.dropout
        self.attention_dropout = params.attention_dropout
        self.norm_attention = params.norm_attention
        assert (
            self.dim % self.n_heads == 0
        ), "transformer dim must be a multiple of n_heads"


        if positional_embeddings is None or positional_embeddings == "alibi":
            self.position_embeddings = None
        elif positional_embeddings == "sinusoidal":
            self.position_embeddings = Embedding(N_MAX_POSITIONS, self.dim)
            create_sinusoidal_embeddings(
                N_MAX_POSITIONS, self.dim, out=self.position_embeddings.weight
            )
        elif positional_embeddings == "learnable":
            self.position_embeddings = Embedding(N_MAX_POSITIONS, self.dim)
        else:
            raise NotImplementedError

        self.use_prior_embeddings = use_prior_embeddings
        if not use_prior_embeddings:
            self.embeddings = Embedding(
                self.n_words, self.dim, padding_idx=self.pad_index
            )
        else:
            self.embeddings = None
        self.layer_norm_emb = nn.LayerNorm(self.dim, eps=1e-12)

        self.attentions = nn.ModuleList()
        self.layer_norm1 = nn.ModuleList()
        self.ffns = nn.ModuleList()
        self.layer_norm2 = nn.ModuleList()
        if self.is_decoder:
            self.layer_norm15 = nn.ModuleList()
            self.encoder_attn = nn.ModuleList()

        for layer_id in range(self.n_layers):
            self.attentions.append(
                MultiHeadAttention(
                    self.n_heads,
                    self.dim,
                    self.dim,
                    dropout=self.attention_dropout,
                    normalized_attention=self.norm_attention,
                )
            )
            self.layer_norm1.append(nn.LayerNorm(self.dim, eps=1e-12))
            if self.is_decoder:
                self.layer_norm15.append(nn.LayerNorm(self.dim, eps=1e-12))
                self.encoder_attn.append(
                    MultiHeadAttention(
                        self.n_heads,
                        self.dim,
                        self.src_dim,
                        dropout=self.attention_dropout,
                        normalized_attention=self.norm_attention,
                    )
                )
            self.ffns.append(
                TransformerFFN(
                    self.dim,
                    self.hidden_dim,
                    self.dim,
                    self.n_hidden_layers,
                    dropout=self.dropout,
                )
            )
            self.layer_norm2.append(nn.LayerNorm(self.dim, eps=1e-12))

        self.cache = None

        if self.with_output:
            assert not self.use_prior_embeddings
            self.proj = nn.Linear(
                self.dim, self.n_words, bias=True
            )
            if params.share_inout_emb:
                self.proj.weight = self.embeddings.weight

    def forward(self, mode, **kwargs):
        if mode == "fwd":
            return self.fwd(**kwargs)
        elif mode == "predict":
            return self.predict(**kwargs)
        else:
            raise Exception("Unknown mode: %s" % mode)

    def fwd(
        self,
        x,
        lengths,
        causal,
        src_enc=None,
        src_len=None,
        positions=None,
        use_cache=False,
    ):

        slen, bs = x.size()[:2]
        assert lengths.size(0) == bs
        assert lengths.max().item() <= slen
        x = x.transpose(0, 1)
        assert (src_enc is None) == (src_len is None)
        if src_enc is not None:
            assert self.is_decoder
            assert src_enc.size(0) == bs
        assert not (use_cache and self.cache is None)

        mask, attn_mask = get_masks(slen, lengths, causal)
        if self.is_decoder and src_enc is not None:
            src_mask = (
                torch.arange(src_len.max(), dtype=torch.long, device=lengths.device)
                < src_len[:, None]
            )

        if positions is None:
            positions = x.new(slen).long()
            positions = torch.arange(slen, out=positions).unsqueeze(0)
        else:
            assert positions.size() == (slen, bs)
            positions = positions.transpose(0, 1)

        if use_cache:
            _slen = slen - self.cache["slen"]
            x = x[:, -_slen:]
            positions = positions[:, -_slen:]
            mask = mask[:, -_slen:]
            attn_mask = attn_mask[:, -_slen:]

        if TransformerModel.STORE_OUTPUTS and not self.training:
            self.outputs = []

        if not self.use_prior_embeddings:
            tensor = self.embeddings(x)
        else:
            tensor = x

        if self.position_embeddings is not None:
            tensor = tensor + self.position_embeddings(positions).expand_as(tensor)
        tensor = self.layer_norm_emb(tensor)
        tensor = F.dropout(tensor, p=self.dropout, training=self.training)
        tensor *= mask.unsqueeze(-1).to(tensor.dtype)
        if TransformerModel.STORE_OUTPUTS and not self.training:
            self.outputs.append(tensor.detach().cpu())

        for i in range(self.n_layers):

            self.attentions[i].cache = self.cache
            attn = self.attentions[i](tensor, attn_mask, use_cache=use_cache)
            attn = F.dropout(attn, p=self.dropout, training=self.training)
            tensor = tensor + attn
            tensor = self.layer_norm1[i](tensor)

            if self.is_decoder and src_enc is not None:
                self.encoder_attn[i].cache = self.cache
                attn = self.encoder_attn[i](
                    tensor, src_mask, kv=src_enc, use_cache=use_cache
                )
                attn = F.dropout(attn, p=self.dropout, training=self.training)
                tensor = tensor + attn
                tensor = self.layer_norm15[i](tensor)

            tensor = tensor + self.ffns[i](tensor)
            tensor = self.layer_norm2[i](tensor)

            tensor *= mask.unsqueeze(-1).to(tensor.dtype)
            if TransformerModel.STORE_OUTPUTS and not self.training:
                self.outputs.append(tensor.detach().cpu())

        if use_cache:
            self.cache["slen"] += tensor.size(1)

        tensor = tensor.transpose(0, 1)

        return tensor

    def predict(self, tensor, pred_mask, y, get_scores):
        x = tensor[pred_mask.unsqueeze(-1).expand_as(tensor)].view(-1, self.dim)
        assert (y == self.pad_index).sum().item() == 0
        scores = self.proj(x).view(-1, self.n_words)
        loss = F.cross_entropy(scores.float(), y, reduction="mean")
        return scores, loss

    def generate(
        self, src_enc, src_len, max_len=200, top_p=1.0, sample_temperature=None
    ):

        bs = len(src_len)
        assert src_enc.size(0) == bs

        generated = src_len.new(max_len, bs)
        generated.fill_(self.pad_index)
        generated[0].fill_(self.eos_index)

        positions = src_len.new(max_len).long()
        positions = (
            torch.arange(max_len, out=positions).unsqueeze(1).expand(max_len, bs)
        )

        cur_len = 1
        gen_len = src_len.clone().fill_(1)
        unfinished_sents = src_len.clone().fill_(1)

        self.cache = {"slen": 0}
        while cur_len < max_len:

            tensor = self.forward(
                "fwd",
                x=generated[:cur_len],
                lengths=gen_len,
                positions=positions[:cur_len],
                causal=True,
                src_enc=src_enc,
                src_len=src_len,
                use_cache=True,
            )
            assert tensor.size() == (1, bs, self.dim)
            tensor = tensor.data[-1, :, :].to(self.dtype)
            scores = self.proj(tensor)

            if sample_temperature is None:
                next_words = torch.topk(scores, 1)[1].squeeze(1)
            else:
                next_words = torch.multinomial(
                    F.softmax(scores.float() / sample_temperature, dim=1), num_samples=1
                ).squeeze(1)
            assert next_words.size() == (bs,)

            generated[cur_len] = next_words * unfinished_sents + self.pad_index * (
                1 - unfinished_sents
            )
            gen_len.add_(unfinished_sents)
            unfinished_sents.mul_(next_words.ne(self.eos_index).long())
            cur_len = cur_len + 1

            if unfinished_sents.max() == 0:
                break

        if cur_len == max_len:
            generated[-1].masked_fill_(unfinished_sents.byte(), self.eos_index)
        assert (generated == self.eos_index).sum() == 2 * bs
        generated = generated.unsqueeze(-1).view(generated.shape[0], bs)
        return generated[:cur_len], gen_len

    def generate_beam(
        self,
        src_enc,
        src_len,
        beam_size,
        length_penalty,
        early_stopping,
        max_len=200,
        env=None,
        max_per_skeleton=None,
        diversity_boost_skeletons=None,
        diversity_boost_first_tokens=None,
        diversity_boost_first_token_penalty=5.0,
        diversity_boost_tokens_anywhere=None,
        diversity_boost_anywhere_penalty=6.0,
        score_noise_std=None,
        noise_seed=None,
        deadline_ts=None,
    ):

        assert src_enc.size(0) == src_len.size(0)
        assert beam_size >= 1
        if max_per_skeleton is not None:
            if env is None:
                raise ValueError("generate_beam max_per_skeleton requires env")
            if int(max_per_skeleton) < 1:
                raise ValueError("max_per_skeleton must be >= 1")

        bs = len(src_len)
        diversity_boost_skel_by_sent, diversity_boost_skel_active = _normalize_per_sent_diversity_boost_sets(
            diversity_boost_skeletons, bs, cast_int=False
        )
        diversity_boost_tok_by_sent, diversity_boost_tok_active = _normalize_per_sent_diversity_boost_sets(
            diversity_boost_first_tokens, bs, cast_int=True
        )
        diversity_boost_any_by_sent, diversity_boost_any_active = _normalize_per_sent_diversity_boost_sets(
            diversity_boost_tokens_anywhere, bs, cast_int=True
        )
        if diversity_boost_skel_active and env is None:
            raise ValueError("generate_beam diversity_boost_skeletons requires env")
        diversity_boost_first_token_penalty = float(diversity_boost_first_token_penalty)
        diversity_boost_anywhere_penalty = float(diversity_boost_anywhere_penalty)
        _noise_std = (
            float(score_noise_std)
            if score_noise_std is not None and float(score_noise_std) > 0.0
            else None
        )
        _noise_seed_base = int(noise_seed) if noise_seed is not None else 0
        n_words = self.n_words

        src_enc = (
            src_enc.unsqueeze(1)
            .expand((bs, beam_size) + src_enc.shape[1:])
            .contiguous()
            .view((bs * beam_size,) + src_enc.shape[1:])
        )
        src_len = src_len.unsqueeze(1).expand(bs, beam_size).contiguous().view(-1)

        generated = src_len.new(max_len, bs * beam_size)
        generated.fill_(self.pad_index)
        generated[0].fill_(self.eos_index)

        if max_per_skeleton is not None:
            generated_hyps = [
                SkeletonAwareBeamHypotheses(
                    beam_size,
                    max_len,
                    length_penalty,
                    early_stopping,
                    max_per_skeleton=int(max_per_skeleton),
                )
                for _ in range(bs)
            ]
        else:
            generated_hyps = [
                BeamHypotheses(beam_size, max_len, length_penalty, early_stopping)
                for _ in range(bs)
            ]

        positions = src_len.new(max_len).long()
        positions = (
            torch.arange(max_len, out=positions).unsqueeze(1).expand_as(generated)
        )

        beam_scores = src_enc.new(bs, beam_size).float().fill_(0)
        beam_scores[:, 1:] = -1e9
        beam_scores = beam_scores.view(-1)

        cur_len = 1

        self.cache = {"slen": 0}

        done = [False for _ in range(bs)]
        _beam_dbg = bool(
            diversity_boost_skel_active or diversity_boost_tok_active or diversity_boost_any_active or _noise_std
        )
        if _beam_dbg:
            print(
                f"[sr-debug] generate_beam start: bs={bs} beam={beam_size} "
                f"max_len={max_len} n_words={n_words} "
                f"diversity_boost_skel={diversity_boost_skel_active} diversity_boost_tok={diversity_boost_tok_active} "
                f"diversity_boost_any={diversity_boost_any_active} "
                f"score_noise_std={_noise_std}",
                flush=True,
            )
            _beam_t0 = time.time()

        while cur_len < max_len:
            if deadline_ts is not None:
                try:
                    _ignore_dl = False
                    try:
                        from reinsympde.term_selection import (
                            g8cr_parity_legacy_active as _g8cr_leg,
                        )
                        _ignore_dl = bool(_g8cr_leg())
                    except Exception:
                        _ignore_dl = False
                    if (not _ignore_dl) and time.time() >= float(deadline_ts):
                        if _beam_dbg:
                            print(
                                f"[sr-debug] generate_beam deadline abort "
                                f"cur_len={cur_len}/{max_len} "
                                f"elapsed={time.time() - _beam_t0:.2f}s",
                                flush=True,
                            )
                        break
                except Exception:
                    pass
            if _beam_dbg and (cur_len == 1 or cur_len % 10 == 0):
                n_done = sum(1 for d in done if d)
                print(
                    f"[sr-debug] generate_beam cur_len={cur_len}/{max_len} "
                    f"sent_done={n_done}/{bs} "
                    f"elapsed={time.time() - _beam_t0:.2f}s",
                    flush=True,
                )

            tensor = self.forward(
                "fwd",
                x=generated[:cur_len],
                lengths=src_len.new(bs * beam_size).fill_(cur_len),
                positions=positions[:cur_len],
                causal=True,
                src_enc=src_enc,
                src_len=src_len,
                use_cache=True,
            )

            assert tensor.size() == (1, bs * beam_size, self.dim)
            if self.apex:
                tensor = tensor.data[-1, :, :].to(self.dtype)
            else:
                tensor = tensor.data[
                    -1, :, :
                ]
            scores = self.proj(tensor)
            scores = F.log_softmax(scores.float(), dim=-1)

            _mb_boost = getattr(self, "nrob_mul_mutation_bias_boost", None)
            _mb_mul_id = getattr(self, "nrob_mul_mutation_bias_mul_id", None)
            if (
                _mb_boost is not None
                and float(_mb_boost) > 0.0
                and _mb_mul_id is not None
            ):
                try:
                    scores[:, int(_mb_mul_id)] = scores[:, int(_mb_mul_id)] + float(
                        _mb_boost
                    )
                except Exception:
                    pass
            assert scores.size() == (bs * beam_size, n_words)

            if cur_len == 1 and diversity_boost_tok_active:
                for sent_id in range(bs):
                    toks = diversity_boost_tok_by_sent[sent_id]
                    if not toks:
                        continue
                    row_slice = slice(sent_id * beam_size, (sent_id + 1) * beam_size)
                    for tok in toks:
                        if 0 <= tok < n_words:
                            scores[row_slice, tok] = (
                                scores[row_slice, tok] - diversity_boost_first_token_penalty
                            )

            if diversity_boost_any_active:
                for sent_id in range(bs):
                    toks = diversity_boost_any_by_sent[sent_id]
                    if not toks:
                        continue
                    row_slice = slice(sent_id * beam_size, (sent_id + 1) * beam_size)
                    for tok in toks:
                        if tok == self.eos_index or tok == self.pad_index:
                            continue
                        if 0 <= tok < n_words:
                            scores[row_slice, tok] = (
                                scores[row_slice, tok] - diversity_boost_anywhere_penalty
                            )

            if _noise_std is not None:
                _gen = torch.Generator(device=scores.device)
                _gen.manual_seed(int(_noise_seed_base) + int(cur_len))
                _u = torch.rand(
                    scores.shape,
                    generator=_gen,
                    device=scores.device,
                    dtype=scores.dtype,
                ).clamp_(1e-10, 1.0 - 1e-10)
                _gumbel = -torch.log(-torch.log(_u))
                scores = scores + float(_noise_std) * _gumbel

            _scores = scores + beam_scores[:, None].expand_as(
                scores
            )
            _scores = _scores.view(bs, beam_size * n_words)

            next_scores, next_words = torch.topk(
                _scores, 2 * beam_size, dim=1, largest=True, sorted=True
            )
            assert next_scores.size() == next_words.size() == (bs, 2 * beam_size)

            next_batch_beam = []

            for sent_id in range(bs):

                done[sent_id] = done[sent_id] or generated_hyps[sent_id].is_done(
                    next_scores[sent_id].max().item()
                )
                if done[sent_id]:
                    next_batch_beam.extend(
                        [(0, self.pad_index, 0)] * beam_size
                    )
                    continue

                next_sent_beam = []

                for idx, value in zip(next_words[sent_id], next_scores[sent_id]):

                    beam_id = torch.div(idx, n_words, rounding_mode="trunc")
                    word_id = idx % n_words

                    if word_id == self.eos_index or cur_len + 1 == max_len:
                        hyp_tensor = (
                            generated[:cur_len, sent_id * beam_size + beam_id]
                            .clone()
                            .cpu()
                        )
                        skel_key = None
                        if env is not None and (
                            max_per_skeleton is not None or diversity_boost_skel_active
                        ):
                            skel_key = skeleton_key_from_hyp_tensor(
                                env, hyp_tensor, self.eos_index
                            )
                        sent_diversity_boost = diversity_boost_skel_by_sent[sent_id]
                        if (
                            skel_key is not None
                            and sent_diversity_boost
                            and skel_key in sent_diversity_boost
                        ):
                            pass
                        elif max_per_skeleton is not None:
                            generated_hyps[sent_id].add(
                                hyp_tensor, value.item(), skeleton_key=skel_key
                            )
                        else:
                            generated_hyps[sent_id].add(hyp_tensor, value.item())
                    else:
                        next_sent_beam.append(
                            (value, word_id, sent_id * beam_size + beam_id)
                        )

                    if len(next_sent_beam) == beam_size:
                        break

                assert len(next_sent_beam) == 0 if cur_len + 1 == max_len else beam_size
                if len(next_sent_beam) == 0:
                    next_sent_beam = [
                        (0, self.pad_index, 0)
                    ] * beam_size
                next_batch_beam.extend(next_sent_beam)
                assert len(next_batch_beam) == beam_size * (sent_id + 1)

            assert len(next_batch_beam) == bs * beam_size
            beam_scores = beam_scores.new([x[0] for x in next_batch_beam])
            beam_words = generated.new([x[1] for x in next_batch_beam])
            beam_idx = src_len.new([x[2] for x in next_batch_beam])

            generated = generated[:, beam_idx]
            generated[cur_len] = beam_words
            for k in self.cache.keys():
                if k != "slen":
                    self.cache[k] = (
                        self.cache[k][0][beam_idx],
                        self.cache[k][1][beam_idx],
                    )
            cur_len = cur_len + 1

            if all(done):
                break

        if _beam_dbg:
            print(
                f"[sr-debug] generate_beam finished: cur_len={cur_len} "
                f"elapsed={time.time() - _beam_t0:.3f}s "
                f"n_hyp={[len(h.hyp) for h in generated_hyps]}",
                flush=True,
            )

        tgt_len = src_len.new(bs)
        best = []

        for i, hypotheses in enumerate(generated_hyps):
            if not hypotheses.hyp:
                best_hyp = generated[:cur_len, i * beam_size].clone().cpu()
            else:
                best_hyp = max(hypotheses.hyp, key=lambda x: x[0])[1]
            tgt_len[i] = len(best_hyp) + 1
            best.append(best_hyp)

        decoded = src_len.new(tgt_len.max().item(), bs).fill_(self.pad_index)
        for i, hypo in enumerate(best):
            decoded[: tgt_len[i] - 1, i] = hypo
            decoded[tgt_len[i] - 1, i] = self.eos_index

        assert (decoded == self.eos_index).sum() == 2 * bs

        return decoded, tgt_len, generated_hyps

    def run_diversity_boost_restart_beam(
        self,
        src_enc,
        src_len,
        beam_size,
        length_penalty,
        max_len,
        env,
        diversity_boost_rounds=4,
        diversity_boost_first_token_penalty=5.0,
        diversity_boost_pool_target=None,
        initial_diversity_boost_skeletons=None,
        initial_diversity_boost_first_tokens=None,
        initial_diversity_boost_tokens_anywhere=None,
        initial_banned_families=None,
        diversity_boost_anywhere_penalty=6.0,
        score_noise_std=None,
        noise_seed=None,
        max_per_skeleton=None,
        deadline_ts=None,
        family_mode=None,
        family_ban_top_m=1,
        max_banned_families=8,
        anywhere_token_growth=False,
        stagnation_diversity_escalate=None,
        family_ban_protect_mul=False,
        family_ban_protect_mul_mode="legacy",
        stagnation_exit_patience=None,
        candidate_census=False,
        census_top_k=32,
        census_term_names=None,
        postpool_ledger=False,
    ):
        from collections import Counter

        do_candidate_census = bool(candidate_census)
        do_postpool_ledger = bool(postpool_ledger)
        try:
            _census_top_k = int(census_top_k) if census_top_k is not None else 32
        except Exception:
            _census_top_k = 32
        _census_term_names = None
        if census_term_names is not None:
            try:
                _census_term_names = [str(t) for t in list(census_term_names)]
            except Exception:
                _census_term_names = None

        bs = int(src_len.size(0))
        beam_size = int(beam_size)
        if diversity_boost_pool_target is None or int(diversity_boost_pool_target) <= 0:
            pool_target = beam_size
        else:
            pool_target = int(diversity_boost_pool_target)
        if max_per_skeleton is not None and int(max_per_skeleton) > 0:
            mps = int(max_per_skeleton)
        else:
            mps = None

        use_family = family_mode is not None
        fam_ban_top_m = max(0, int(family_ban_top_m))
        fam_ban_cap = max(0, int(max_banned_families))
        protect_mul_families = bool(family_ban_protect_mul)
        protect_mul_mode = str(family_ban_protect_mul_mode or "legacy")
        grow_anywhere = bool(anywhere_token_growth) and use_family
        if stagnation_diversity_escalate is None:
            do_stagnation_escalate = use_family
        else:
            do_stagnation_escalate = bool(stagnation_diversity_escalate)
        stag_exit_patience = (
            int(stagnation_exit_patience)
            if stagnation_exit_patience is not None
            and int(stagnation_exit_patience) > 0
            else 0
        )

        diversity_boost_skeletons, _ = _normalize_per_sent_diversity_boost_sets(
            initial_diversity_boost_skeletons, bs, cast_int=False
        )
        diversity_boost_first_tokens, _ = _normalize_per_sent_diversity_boost_sets(
            initial_diversity_boost_first_tokens, bs, cast_int=True
        )
        diversity_boost_tokens_anywhere, _ = _normalize_per_sent_diversity_boost_sets(
            initial_diversity_boost_tokens_anywhere, bs, cast_int=True
        )
        init_banned_families_norm, _ = _normalize_per_sent_diversity_boost_sets(
            initial_banned_families, bs, cast_int=False
        )
        pools = [[] for _ in range(bs)]
        pool_keys = [set() for _ in range(bs)]
        key_to_family = [{} for _ in range(bs)]
        if use_family and initial_banned_families is not None:
            banned_families = []
            for _sid in range(bs):
                _seeded = set()
                for _fam in init_banned_families_norm[_sid]:
                    if _fam is None:
                        continue
                    _seeded.add(_fam)
                banned_families.append(_seeded)
        else:
            banned_families = [set() for _ in range(bs)]
        round1_dominant_family = [None] * bs
        anywhere_growth_paused = [False] * bs
        stagnant_streak = [0] * bs
        diagnostics_by_bs = [[] for _ in range(bs)]
        done = [False] * bs

        if score_noise_std is not None and float(score_noise_std) > 0.0:
            active_noise = float(score_noise_std)
        else:
            active_noise = 0.0

        init_skel_sizes = [len(s) for s in diversity_boost_skeletons]
        init_tok_sizes = [len(s) for s in diversity_boost_first_tokens]
        init_any_sizes = [len(s) for s in diversity_boost_tokens_anywhere]
        init_fam_sizes = [len(s) for s in banned_families]
        print(
            f"[sr-debug] diversity_boost_restart start: bs={bs} beam={beam_size} "
            f"rounds={int(diversity_boost_rounds)} pool_target={pool_target} "
            f"max_len={int(max_len)} "
            f"init_skel_sizes={init_skel_sizes} "
            f"init_tok_sizes={init_tok_sizes} "
            f"init_any_sizes={init_any_sizes} "
            f"init_fam_sizes={init_fam_sizes} "
            f"score_noise_std={score_noise_std} "
            f"family_mode={family_mode} "
            f"stagnation_escalate={do_stagnation_escalate}",
            flush=True,
        )

        last_round_wall_s = None
        for round_idx in range(1, int(diversity_boost_rounds) + 1):
            if deadline_ts is not None:
                try:
                    _now_dl = time.time()
                    _dl_abs = float(deadline_ts)
                    _est_next = (
                        float(last_round_wall_s)
                        if last_round_wall_s is not None
                        else 2.0
                    )
                    _past = _now_dl >= _dl_abs
                    _no_fit = (
                        int(round_idx) >= 2 and (_now_dl + _est_next) > _dl_abs
                    )
                except Exception:
                    _past = False
                    _no_fit = False
                if _past or _no_fit:
                    for sent_id in range(bs):
                        diagnostics_by_bs[sent_id].append(
                            {
                                "round": int(round_idx),
                                "interrupted": "deadline",
                                "deadline_reason": (
                                    "past_ts" if _past else "no_fit_next_round"
                                ),
                            }
                        )
                    print(
                        f"[sr-debug] diversity_boost_restart deadline skip round "
                        f"{round_idx}: past={_past} no_fit={_no_fit} "
                        f"est_next={_est_next:.3f}s",
                        flush=True,
                    )
                    break
            if all(done):
                print(
                    f"[sr-debug] diversity_boost_restart early-stop before round "
                    f"{round_idx}: all {bs} samples done",
                    flush=True,
                )
                break
            n_active = sum(1 for d in done if not d)
            round_noise = active_noise if active_noise > 0.0 else None
            print(
                f"[sr-debug] diversity_boost round {round_idx}/{int(diversity_boost_rounds)} "
                f"begin: active={n_active}/{bs} "
                f"pool_sizes={[len(k) for k in pool_keys]} "
                f"score_noise={round_noise}",
                flush=True,
            )
            t_round0 = time.time()
            self.cache = {"slen": 0}
            _round_noise_seed = None
            if noise_seed is not None:
                _round_noise_seed = int(noise_seed) + int(round_idx)
            elif round_noise is not None:
                _round_noise_seed = int(round_idx) * 1009
            _, _, generated_hyps = self.generate_beam(
                src_enc,
                src_len,
                beam_size=beam_size,
                length_penalty=float(length_penalty),
                early_stopping=False,
                max_len=int(max_len),
                env=env,
                max_per_skeleton=mps,
                diversity_boost_skeletons=diversity_boost_skeletons,
                diversity_boost_first_tokens=diversity_boost_first_tokens,
                diversity_boost_first_token_penalty=float(diversity_boost_first_token_penalty),
                diversity_boost_tokens_anywhere=diversity_boost_tokens_anywhere,
                diversity_boost_anywhere_penalty=float(diversity_boost_anywhere_penalty),
                score_noise_std=round_noise,
                noise_seed=_round_noise_seed,
                deadline_ts=deadline_ts,
            )
            last_round_wall_s = float(time.time() - t_round0)
            print(
                f"[sr-debug] diversity_boost round {round_idx} generate_beam done "
                f"in {last_round_wall_s:.3f}s",
                flush=True,
            )
            if deadline_ts is not None:
                try:
                    _ignore_dl = False
                    try:
                        from reinsympde.term_selection import (
                            g8cr_parity_legacy_active as _g8cr_leg,
                        )
                        _ignore_dl = bool(_g8cr_leg())
                    except Exception:
                        _ignore_dl = False
                    if (not _ignore_dl) and time.time() >= float(deadline_ts):
                        for sent_id in range(bs):
                            diagnostics_by_bs[sent_id].append(
                                {
                                    "round": int(round_idx),
                                    "interrupted": "deadline",
                                    "deadline_reason": "mid_beam_abort",
                                }
                            )
                        print(
                            f"[sr-debug] diversity_boost_restart deadline mid-beam "
                            f"abort after round {round_idx}",
                            flush=True,
                        )
                        break
                except Exception:
                    pass

            escalate_this_round = False
            for sent_id in range(bs):
                if done[sent_id]:
                    continue
                finished = list(generated_hyps[sent_id].hyp) if generated_hyps else []
                finished = sorted(finished, key=lambda item: item[0], reverse=True)
                pool_before = len(pool_keys[sent_id])
                banned_before = len(banned_families[sent_id])
                allow_anywhere_grow = (
                    grow_anywhere and not anywhere_growth_paused[sent_id]
                )

                skel_list = []
                fam_list = []
                best_by_skel = {}
                members_by_fam = {}
                n_invalid_finished = 0
                round_census = []
                for rank_i, (score, hyp) in enumerate(finished):
                    key = skeleton_key_from_hyp_tensor(env, hyp, self.eos_index)
                    if key is None:
                        key = "__invalid_{}_{}_{}".format(
                            sent_id, round_idx, len(skel_list)
                        )
                    if isinstance(key, str) and key.startswith("__invalid_"):
                        n_invalid_finished += 1
                        skel_list.append(key)
                        fam_list.append(None)
                        if do_candidate_census:
                            round_census.append(
                                {
                                    "round": int(round_idx),
                                    "rank": int(rank_i),
                                    "score": float(score),
                                    "skeleton_key": key,
                                    "family_key": None,
                                    "invalid": True,
                                    "banned_at_round": False,
                                    "diversity_boost_skel_at_round": False,
                                    "entered_pool": False,
                                    "pool_before": int(pool_before),
                                    "banned_before": int(banned_before),
                                }
                            )
                        continue
                    fam = None
                    if use_family:
                        fam = skeleton_family_key_from_hyp_tensor(
                            env, hyp, self.eos_index, family_mode
                        )
                    skel_list.append(key)
                    fam_list.append(fam)
                    if key not in best_by_skel or score > best_by_skel[key][0]:
                        best_by_skel[key] = (score, hyp)
                    if fam is not None:
                        members_by_fam.setdefault(fam, []).append(
                            (key, hyp, float(score))
                        )
                    banned_at = bool(
                        use_family
                        and fam is not None
                        and fam in banned_families[sent_id]
                    )
                    diversity_boost_at = bool(key in diversity_boost_skeletons[sent_id])
                    entered_pool = False
                    if key in diversity_boost_skeletons[sent_id]:
                        pass
                    elif use_family and fam is not None and fam in banned_families[sent_id]:
                        pass
                    elif key not in pool_keys[sent_id]:
                        pools[sent_id].append((float(score), hyp, key))
                        pool_keys[sent_id].add(key)
                        if use_family:
                            key_to_family[sent_id][key] = fam
                        entered_pool = True
                    else:
                        entered_pool = True
                    if do_candidate_census:
                        round_census.append(
                            {
                                "round": int(round_idx),
                                "rank": int(rank_i),
                                "score": float(score),
                                "skeleton_key": key,
                                "family_key": fam,
                                "invalid": False,
                                "banned_at_round": bool(banned_at),
                                "diversity_boost_skel_at_round": bool(diversity_boost_at),
                                "entered_pool": bool(entered_pool),
                                "pool_before": int(pool_before),
                                "banned_before": int(banned_before),
                            }
                        )

                dominant = None
                first_tok = None
                newly_banned = []
                valid_skel_list = [
                    k
                    for k in skel_list
                    if not (isinstance(k, str) and k.startswith("__invalid_"))
                ]
                if use_family:
                    if int(round_idx) == 1 and fam_list:
                        nonempty = [f for f in fam_list if f is not None]
                        if nonempty:
                            round1_dominant_family[sent_id] = (
                                Counter(nonempty).most_common(1)[0][0]
                            )
                    ranked = [
                        f
                        for f, _c in Counter(
                            f for f in fam_list if f is not None
                        ).most_common()
                    ]
                    for fam in ranked:
                        if len(newly_banned) >= fam_ban_top_m:
                            break
                        if len(banned_families[sent_id]) >= fam_ban_cap:
                            break
                        if fam in banned_families[sent_id]:
                            continue
                        if protect_mul_families:
                            if protect_mul_mode == "binary_only":
                                protected = family_key_has_bare_mul_product(fam)
                            else:
                                protected = family_key_has_mul_product(fam)
                            if protected:
                                continue
                        banned_families[sent_id].add(fam)
                        newly_banned.append(fam)
                        for mem_key, mem_hyp, _sc in members_by_fam.get(fam, []):
                            if isinstance(mem_key, str) and mem_key.startswith(
                                "__invalid_"
                            ):
                                continue
                            diversity_boost_skeletons[sent_id].add(mem_key)
                            mem_tok = first_body_token_id(mem_hyp, self.eos_index)
                            if mem_tok is not None:
                                diversity_boost_first_tokens[sent_id].add(int(mem_tok))
                        if allow_anywhere_grow:
                            member_hyps = [
                                h for _k, h, _s in members_by_fam.get(fam, [])
                            ]
                            if member_hyps:
                                inter = None
                                for h in member_hyps:
                                    ids = body_token_id_set(h, self.eos_index)
                                    inter = ids if inter is None else (inter & ids)
                                if inter:
                                    nonbanned_union = set()
                                    for pk in pool_keys[sent_id]:
                                        pf = key_to_family[sent_id].get(pk)
                                        if pf is None or pf in banned_families[sent_id]:
                                            continue
                                        for _s, ph, pkk in pools[sent_id]:
                                            if pkk == pk:
                                                nonbanned_union |= body_token_id_set(
                                                    ph, self.eos_index
                                                )
                                                break
                                    chars = sorted(inter - nonbanned_union)[:3]
                                    for tid in chars:
                                        diversity_boost_tokens_anywhere[sent_id].add(int(tid))
                    if newly_banned:
                        print(
                            f"[sr-debug] diversity_boost fam-ban round={round_idx} "
                            f"sent={sent_id} banned={newly_banned}",
                            flush=True,
                        )
                    if newly_banned and newly_banned[0] in members_by_fam:
                        first_tok = first_body_token_id(
                            members_by_fam[newly_banned[0]][0][1], self.eos_index
                        )
                    if valid_skel_list:
                        dominant = Counter(valid_skel_list).most_common(1)[0][0]
                else:
                    if valid_skel_list:
                        dominant = Counter(valid_skel_list).most_common(1)[0][0]
                        if (
                            dominant not in diversity_boost_skeletons[sent_id]
                            and dominant in best_by_skel
                        ):
                            diversity_boost_skeletons[sent_id].add(dominant)
                            first_tok = first_body_token_id(
                                best_by_skel[dominant][1], self.eos_index
                            )
                            if first_tok is not None:
                                diversity_boost_first_tokens[sent_id].add(int(first_tok))

                fam_counts = []
                if use_family:
                    fam_counts = Counter(
                        f for f in fam_list if f is not None
                    ).most_common(5)
                r1_fam = round1_dominant_family[sent_id]
                if r1_fam is None or not pool_keys[sent_id]:
                    ux_share = 0.0
                else:
                    n_match = sum(
                        1
                        for k in pool_keys[sent_id]
                        if key_to_family[sent_id].get(k) == r1_fam
                    )
                    ux_share = float(n_match) / float(len(pool_keys[sent_id]))
                banned_list = sorted(banned_families[sent_id])
                pool_after = len(pool_keys[sent_id])
                banned_after = len(banned_families[sent_id])
                new_pool = int(pool_after - pool_before)
                new_fams = int(banned_after - banned_before)
                stagnated = int(round_idx) >= 2 and (
                    new_pool == 0
                    or (use_family and new_fams == 0 and len(newly_banned) == 0)
                )
                anywhere_flood_cleared = False
                if (
                    grow_anywhere
                    and len(finished) > 0
                    and n_invalid_finished >= max(1, len(finished) // 2)
                    and new_pool == 0
                ):
                    if diversity_boost_tokens_anywhere[sent_id]:
                        diversity_boost_tokens_anywhere[sent_id].clear()
                        anywhere_flood_cleared = True
                    anywhere_growth_paused[sent_id] = True
                if do_stagnation_escalate and stagnated:
                    escalate_this_round = True

                if int(new_pool) == 0:
                    stagnant_streak[sent_id] += 1
                else:
                    stagnant_streak[sent_id] = 0
                stagnation_exit_now = False
                if (
                    stag_exit_patience > 0
                    and stagnant_streak[sent_id] >= stag_exit_patience
                ):
                    done[sent_id] = True
                    stagnation_exit_now = True
                    print(
                        f"[sr-debug] diversity_boost stagnation_exit: sent={sent_id} "
                        f"round={round_idx} streak={stagnant_streak[sent_id]} "
                        f"patience={stag_exit_patience}",
                        flush=True,
                    )

                _round_diag = {
                    "round": round_idx,
                    "n_finished": len(finished),
                    "n_invalid_finished": int(n_invalid_finished),
                    "dominant_skeleton": dominant,
                    "diversity_boost_size": len(diversity_boost_skeletons[sent_id]),
                    "pool_unique": len(pool_keys[sent_id]),
                    "first_token_banned": first_tok,
                    "pool_keys": sorted(pool_keys[sent_id]),
                    "diversity_boost_skeletons": sorted(diversity_boost_skeletons[sent_id]),
                    "diversity_boost_first_tokens": sorted(
                        int(t) for t in diversity_boost_first_tokens[sent_id]
                    ),
                    "family_counts": list(fam_counts),
                    "families_banned": list(banned_list),
                    "families_banned_count": len(banned_list),
                    "round1_dominant_family": r1_fam,
                    "ux_family_pool_share": float(ux_share),
                    "anywhere_size": len(diversity_boost_tokens_anywhere[sent_id]),
                    "new_pool_keys": int(new_pool),
                    "new_families_banned": int(new_fams),
                    "stagnated": bool(stagnated),
                    "stagnant_streak": int(stagnant_streak[sent_id]),
                    "score_noise_std_used": (
                        float(round_noise) if round_noise is not None else 0.0
                    ),
                    "anywhere_flood_cleared": bool(anywhere_flood_cleared),
                    "anywhere_growth_paused": bool(
                        anywhere_growth_paused[sent_id]
                    ),
                }
                if _census_term_names is not None:
                    _round_diag["census_term_names"] = list(_census_term_names)
                if stagnation_exit_now:
                    _round_diag["interrupted"] = "stagnation_exit"
                if do_candidate_census:
                    if _census_top_k > 0 and len(round_census) > _census_top_k:
                        kept = sorted(
                            round_census,
                            key=lambda r: float(r.get("score", float("-inf"))),
                            reverse=True,
                        )[:_census_top_k]
                        _round_diag["candidate_census"] = kept
                        _round_diag["candidate_census_truncated"] = True
                        _round_diag["candidate_census_n_finished"] = int(
                            len(round_census)
                        )
                    else:
                        _round_diag["candidate_census"] = list(round_census)
                        _round_diag["candidate_census_truncated"] = False
                        _round_diag["candidate_census_n_finished"] = int(
                            len(round_census)
                        )
                diagnostics_by_bs[sent_id].append(_round_diag)
                if len(pool_keys[sent_id]) >= pool_target:
                    done[sent_id] = True

            if escalate_this_round and do_stagnation_escalate:
                if active_noise <= 0.0:
                    active_noise = 0.5
                else:
                    active_noise = min(4.0, float(active_noise) * 2.0)
                if mps is not None and int(mps) > 0:
                    mps = min(int(beam_size), int(mps) + 1)
                print(
                    f"[sr-debug] diversity_boost stagnation escalate: "
                    f"next_score_noise={active_noise} mps={mps}",
                    flush=True,
                )

            print(
                f"[sr-debug] diversity_boost round {round_idx} post: "
                f"done={sum(1 for d in done if d)}/{bs} "
                f"pool_sizes={[len(k) for k in pool_keys]} "
                f"diversity_boost_sizes={[len(s) for s in diversity_boost_skeletons]} "
                f"n_finished={[len(generated_hyps[i].hyp) if generated_hyps else 0 for i in range(bs)]}",
                flush=True,
            )

        selected_by_bs = []
        for sent_id in range(bs):
            pool_sorted = sorted(
                pools[sent_id], key=lambda item: item[0], reverse=True
            )
            selected_by_bs.append(
                [(s, h) for s, h, _k in pool_sorted[:beam_size]]
            )
            if do_postpool_ledger:
                _ledger_rows = []
                for _pr, (_ps, _ph, _pk) in enumerate(pool_sorted):
                    _fam = None
                    try:
                        _fam = key_to_family[sent_id].get(_pk)
                    except Exception:
                        _fam = None
                    _ledger_rows.append(
                        {
                            "skeleton_key": _pk,
                            "score": float(_ps),
                            "pool_rank": int(_pr),
                            "selected_into_top_beam": bool(_pr < beam_size),
                        }
                    )
                diagnostics_by_bs[sent_id].append(
                    {
                        "round": -1,
                        "postpool_pool_ledger": _ledger_rows,
                    }
                )
                try:
                    self.last_postpool_pool_rows = list(_ledger_rows)
                except Exception:
                    pass
        print(
            f"[sr-debug] diversity_boost_restart return: "
            f"selected_counts={[len(s) for s in selected_by_bs]}",
            flush=True,
        )
        return selected_by_bs, diagnostics_by_bs

    def generate_diverse_beam(
        self,
        src_enc,
        src_len,
        beam_size,
        length_penalty,
        early_stopping,
        max_len=200,
        num_beam_groups=4,
        diversity_penalty=0.5,
    ):
        if int(num_beam_groups) <= 1 or float(diversity_penalty) == 0.0:
            return self.generate_beam(
                src_enc,
                src_len,
                beam_size=beam_size,
                length_penalty=length_penalty,
                early_stopping=early_stopping,
                max_len=max_len,
            )

        assert src_enc.size(0) == src_len.size(0)
        assert beam_size >= 1
        num_beam_groups = int(num_beam_groups)
        diversity_penalty = float(diversity_penalty)
        if beam_size % num_beam_groups != 0:
            raise ValueError(
                f"beam_size ({beam_size}) must be divisible by "
                f"num_beam_groups ({num_beam_groups})"
            )
        if num_beam_groups < 2:
            raise ValueError("num_beam_groups must be >= 2 for diverse beam search")

        group_size = beam_size // num_beam_groups
        bs = len(src_len)
        n_words = self.n_words

        src_enc = (
            src_enc.unsqueeze(1)
            .expand((bs, beam_size) + src_enc.shape[1:])
            .contiguous()
            .view((bs * beam_size,) + src_enc.shape[1:])
        )
        src_len = src_len.unsqueeze(1).expand(bs, beam_size).contiguous().view(-1)

        generated = src_len.new(max_len, bs * beam_size)
        generated.fill_(self.pad_index)
        generated[0].fill_(self.eos_index)

        generated_hyps = [
            BeamHypotheses(beam_size, max_len, length_penalty, early_stopping)
            for _ in range(bs)
        ]

        positions = src_len.new(max_len).long()
        positions = (
            torch.arange(max_len, out=positions).unsqueeze(1).expand_as(generated)
        )

        beam_scores = src_enc.new(bs, beam_size).float().fill_(-1e9)
        for g in range(num_beam_groups):
            beam_scores[:, g * group_size] = 0.0
        beam_scores = beam_scores.view(-1)

        cur_len = 1
        self.cache = {"slen": 0}
        done = [False for _ in range(bs)]

        while cur_len < max_len:
            tensor = self.forward(
                "fwd",
                x=generated[:cur_len],
                lengths=src_len.new(bs * beam_size).fill_(cur_len),
                positions=positions[:cur_len],
                causal=True,
                src_enc=src_enc,
                src_len=src_len,
                use_cache=True,
            )
            assert tensor.size() == (1, bs * beam_size, self.dim)
            if self.apex:
                tensor = tensor.data[-1, :, :].to(self.dtype)
            else:
                tensor = tensor.data[-1, :, :]
            scores = self.proj(tensor)
            scores = F.log_softmax(scores.float(), dim=-1)

            _mb_boost = getattr(self, "nrob_mul_mutation_bias_boost", None)
            _mb_mul_id = getattr(self, "nrob_mul_mutation_bias_mul_id", None)
            if (
                _mb_boost is not None
                and float(_mb_boost) > 0.0
                and _mb_mul_id is not None
            ):
                try:
                    scores[:, int(_mb_mul_id)] = scores[:, int(_mb_mul_id)] + float(
                        _mb_boost
                    )
                except Exception:
                    pass
            assert scores.size() == (bs * beam_size, n_words)

            next_batch_beam = [None] * (bs * beam_size)

            for sent_id in range(bs):
                if done[sent_id]:
                    for bi in range(beam_size):
                        next_batch_beam[sent_id * beam_size + bi] = (
                            0,
                            self.pad_index,
                            0,
                        )
                    continue

                sent_offset = sent_id * beam_size
                sent_scores = scores[sent_offset : sent_offset + beam_size]
                sent_beam_scores = beam_scores[sent_offset : sent_offset + beam_size]
                group_chosen_tokens = []

                for g in range(num_beam_groups):
                    g0 = g * group_size
                    g1 = g0 + group_size
                    group_logprobs = sent_scores[g0:g1].clone()
                    if g > 0 and group_chosen_tokens:
                        for tok in group_chosen_tokens:
                            group_logprobs[:, int(tok)] -= diversity_penalty

                    group_scores = group_logprobs + sent_beam_scores[g0:g1, None]
                    flat = group_scores.view(group_size * n_words)
                    topk = min(2 * group_size, flat.numel())
                    next_scores, next_words = torch.topk(
                        flat, topk, dim=0, largest=True, sorted=True
                    )

                    next_group_beam = []
                    for idx, value in zip(next_words, next_scores):
                        local_beam_id = torch.div(idx, n_words, rounding_mode="trunc")
                        word_id = idx % n_words
                        global_beam_id = g0 + int(local_beam_id.item())
                        batch_beam_idx = sent_offset + global_beam_id

                        if word_id == self.eos_index or cur_len + 1 == max_len:
                            generated_hyps[sent_id].add(
                                generated[:cur_len, batch_beam_idx].clone().cpu(),
                                value.item(),
                            )
                        else:
                            next_group_beam.append(
                                (value.item(), int(word_id.item()), batch_beam_idx)
                            )
                            group_chosen_tokens.append(int(word_id.item()))

                        if len(next_group_beam) == group_size:
                            break

                    if len(next_group_beam) == 0:
                        next_group_beam = [
                            (0, self.pad_index, 0)
                        ] * group_size
                    elif len(next_group_beam) < group_size:
                        next_group_beam.extend(
                            [(0, self.pad_index, 0)]
                            * (group_size - len(next_group_beam))
                        )

                    for j, item in enumerate(next_group_beam):
                        next_batch_beam[sent_offset + g0 + j] = item

                best_cont = max(
                    (
                        item[0]
                        for item in next_batch_beam[
                            sent_offset : sent_offset + beam_size
                        ]
                        if item is not None and item[1] != self.pad_index
                    ),
                    default=-1e9,
                )
                done[sent_id] = done[sent_id] or generated_hyps[sent_id].is_done(
                    best_cont
                )

            assert all(x is not None for x in next_batch_beam)
            beam_scores = beam_scores.new([x[0] for x in next_batch_beam])
            beam_words = generated.new([x[1] for x in next_batch_beam])
            beam_idx = src_len.new([x[2] for x in next_batch_beam])

            generated = generated[:, beam_idx]
            generated[cur_len] = beam_words
            for k in self.cache.keys():
                if k != "slen":
                    self.cache[k] = (
                        self.cache[k][0][beam_idx],
                        self.cache[k][1][beam_idx],
                    )
            cur_len = cur_len + 1
            if all(done):
                break

        tgt_len = src_len.new(bs)
        best = []
        for i, hypotheses in enumerate(generated_hyps):
            if not hypotheses.hyp:
                best_hyp = generated[:cur_len, i * beam_size].clone().cpu()
            else:
                best_hyp = max(hypotheses.hyp, key=lambda x: x[0])[1]
            tgt_len[i] = len(best_hyp) + 1
            best.append(best_hyp)

        decoded = src_len.new(tgt_len.max().item(), bs).fill_(self.pad_index)
        for i, hypo in enumerate(best):
            decoded[: tgt_len[i] - 1, i] = hypo
            decoded[tgt_len[i] - 1, i] = self.eos_index

        assert (decoded == self.eos_index).sum() == 2 * bs
        return decoded, tgt_len, generated_hyps


class BeamHypotheses(object):
    def __init__(self, n_hyp, max_len, length_penalty, early_stopping):
        self.max_len = max_len - 1
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.n_hyp = n_hyp
        self.hyp = []
        self.worst_score = 1e9

    def __len__(self):
        return len(self.hyp)

    def add(self, hyp, sum_logprobs, skeleton_key=None):
        score = sum_logprobs / len(hyp) ** self.length_penalty
        if len(self) < self.n_hyp or score > self.worst_score:
            self.hyp.append((score, hyp))
            if len(self) > self.n_hyp:
                sorted_scores = sorted(
                    [(s, idx) for idx, (s, _) in enumerate(self.hyp)]
                )
                del self.hyp[sorted_scores[0][1]]
                self.worst_score = sorted_scores[1][0]
            else:
                self.worst_score = min(score, self.worst_score)
            return True
        return False

    def is_done(self, best_sum_logprobs):
        if len(self) < self.n_hyp:
            return False
        elif self.early_stopping:
            return True
        else:
            return (
                self.worst_score
                >= best_sum_logprobs / self.max_len ** self.length_penalty
            )


def _normalize_per_sent_diversity_boost_sets(value, bs, cast_int=False):
    empty = [set() for _ in range(bs)]
    if value is None:
        return empty, False

    def _as_set(items):
        if items is None:
            return set()
        if cast_int:
            return set(int(t) for t in items)
        return set(items)

    if isinstance(value, (list, tuple)) and len(value) == bs:
        if bs == 0:
            return [], False
        first = value[0]
        if bs > 1 or isinstance(first, (set, list, tuple, type(None))):
            if value and all(isinstance(x, int) for x in value):
                shared = _as_set(value)
                return [set(shared) for _ in range(bs)], bool(shared)
            out = [_as_set(v) for v in value]
            return out, any(bool(s) for s in out)

    shared = _as_set(value)
    return [set(shared) for _ in range(bs)], bool(shared)


def skeleton_key_from_tree(env, tree):
    if tree is None:
        return None
    try:
        skel, _ = env.generator.function_to_skeleton(tree, constants_with_idx=False)
        if hasattr(skel, "infix"):
            return skel.infix()
        return str(skel)
    except Exception:
        return None


def _is_constant_leaf_node(node):
    if node is None or getattr(node, "children", None) is None:
        return False
    if len(node.children) != 0:
        return False
    value = str(node.value)
    if value.startswith("CONSTANT"):
        return True
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _collapse_affine_wrappers(node):
    if node is None:
        return None
    if getattr(node, "children", None):
        node.children = [_collapse_affine_wrappers(c) for c in node.children]
    changed = True
    while changed:
        changed = False
        children = getattr(node, "children", None) or []
        if len(children) == 2 and str(node.value) in ("add", "mul"):
            left, right = children[0], children[1]
            left_c = _is_constant_leaf_node(left)
            right_c = _is_constant_leaf_node(right)
            if left_c and not right_c:
                node = right
                changed = True
            elif right_c and not left_c:
                node = left
                changed = True
    return node


def _unwrap_single_unary_leaf(node, unaries):
    if node is None:
        return None
    children = getattr(node, "children", None) or []
    if (
        len(children) == 1
        and str(node.value) in unaries
        and len(children[0].children) == 0
        and not _is_constant_leaf_node(children[0])
    ):
        return children[0]
    return node


def _node_family_infix(node):
    if node is None:
        return None
    if hasattr(node, "infix"):
        return node.infix()
    return str(node)


_LEAF_ABSTRACT_PLACEHOLDER = "LEAF"


def family_key_has_mul_product(fam) -> bool:
    if not isinstance(fam, str) or not fam:
        return False
    return " mul " in fam


def family_key_has_bare_mul_product(fam) -> bool:
    if not isinstance(fam, str) or not fam:
        return False

    def _has_unary_call(s: str) -> bool:
        for j, ch in enumerate(s):
            if ch == "(":
                prev = s[j - 1] if j > 0 else ""
                if prev.isalnum() or prev == "_":
                    return True
        return False

    def _enclosing_paren_bounds(mul_i: int):
        depth = 0
        left = None
        for j in range(mul_i - 1, -1, -1):
            if fam[j] == ")":
                depth += 1
            elif fam[j] == "(":
                if depth == 0:
                    left = j
                    break
                depth -= 1
        if left is None:
            return None
        depth = 0
        right = None
        for j in range(mul_i + 5, len(fam)):
            if fam[j] == "(":
                depth += 1
            elif fam[j] == ")":
                if depth == 0:
                    right = j
                    break
                depth -= 1
        if right is None:
            return None
        return left, right

    muls = []
    stack = []
    i = 0
    n = len(fam)
    while i < n:
        ch = fam[i]
        if ch == "(":
            prev = fam[i - 1] if i > 0 else ""
            if prev.isalnum() or prev == "_":
                stack.append("unary")
            else:
                stack.append("binary")
            i += 1
            continue
        if ch == ")":
            if stack:
                stack.pop()
            i += 1
            continue
        if fam.startswith(" mul ", i):
            muls.append((i, "unary" in stack))
            i += 5
            continue
        i += 1

    found_clean = False
    for mul_i, inside_unary in muls:
        if inside_unary:
            continue
        bounds = _enclosing_paren_bounds(mul_i)
        if bounds is None:
            continue
        left, right = bounds
        left_op = fam[left + 1 : mul_i]
        right_op = fam[mul_i + 5 : right]
        if _has_unary_call(left_op) or _has_unary_call(right_op):
            return False
        found_clean = True
    return found_clean


def _abstract_all_leaves(node):
    if node is None:
        return None
    children = getattr(node, "children", None) or []
    if len(children) == 0:
        node.value = _LEAF_ABSTRACT_PLACEHOLDER
        return node
    node.children = [_abstract_all_leaves(c) for c in children]
    return node


def skeleton_family_key(env, tree, mode):
    if tree is None or mode is None:
        return None
    mode_s = str(mode)
    if mode_s not in ("affine", "affine_unary", "leaf_abstract"):
        return None
    try:
        skel, _ = env.generator.function_to_skeleton(tree, constants_with_idx=False)
    except Exception:
        return None
    unaries = set(getattr(env.generator, "unaries", []) or [])
    try:
        if hasattr(skel, "nodes"):
            parts = []
            for n in skel.nodes:
                collapsed = _collapse_affine_wrappers(n)
                if mode_s == "affine_unary":
                    collapsed = _unwrap_single_unary_leaf(collapsed, unaries)
                elif mode_s == "leaf_abstract":
                    collapsed = _abstract_all_leaves(collapsed)
                infix = _node_family_infix(collapsed)
                if infix is not None:
                    parts.append(infix)
            return " | ".join(parts) if parts else None
        collapsed = _collapse_affine_wrappers(skel)
        if mode_s == "affine_unary":
            collapsed = _unwrap_single_unary_leaf(collapsed, unaries)
        elif mode_s == "leaf_abstract":
            collapsed = _abstract_all_leaves(collapsed)
        return _node_family_infix(collapsed)
    except Exception:
        return None


def _census_split_top_binary_infix(s):
    s = (s or "").strip()
    if len(s) < 5 or s[0] != "(" or s[-1] != ")":
        return None
    inner = s[1:-1]
    depth = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth -= 1
            i += 1
            continue
        if depth == 0:
            for op in ("add", "mul", "sub"):
                token = f" {op} "
                if inner.startswith(token, i):
                    left = inner[:i].strip()
                    right = inner[i + len(token) :].strip()
                    if left and right:
                        return left, op, right
        i += 1
    return None


def _census_collapse_constant_wrappers_text(s):
    s = (s or "").strip()
    if not s:
        return s
    parts = _census_split_top_binary_infix(s)
    if parts is None:
        return s
    left, op, right = parts
    left = _census_collapse_constant_wrappers_text(left)
    right = _census_collapse_constant_wrappers_text(right)
    if op in ("add", "mul"):
        if left == "CONSTANT" and right != "CONSTANT":
            return right
        if right == "CONSTANT" and left != "CONSTANT":
            return left
    return f"({left} {op} {right})"


def _census_text_has_unary_op(text, op_name):
    import re

    return bool(
        re.search(
            rf"\b{re.escape(str(op_name).lower())}\s*\(",
            str(text or "").lower(),
        )
    )


def _census_sibling_strip_skeleton(skel_key, collapse_ops=None):
    s = (skel_key or "").strip()
    if not s:
        return None
    ops = [str(o).lower() for o in (collapse_ops or []) if o is not None]
    unary_names = [
        n
        for n in (
            "arctan",
            "arcsin",
            "arccos",
            "sin",
            "cos",
            "tan",
            "exp",
            "log",
            "sqrt",
            "abs",
        )
        if (n in ops) or _census_text_has_unary_op(s, n)
    ]

    def _side_is_unary_wrapped(side):
        side_l = str(side or "").lower()
        return any(_census_text_has_unary_op(side_l, n) for n in unary_names)

    parts = _census_split_top_binary_infix(s)
    if parts is not None:
        left, op, right = parts
        if op == "mul" and (
            _side_is_unary_wrapped(left) ^ _side_is_unary_wrapped(right)
        ):
            kept = right if _side_is_unary_wrapped(left) else left
            kept = _census_collapse_constant_wrappers_text(kept)
            if kept and kept != s:
                return kept
        if op in ("add", "sub") and (
            _side_is_unary_wrapped(left) ^ _side_is_unary_wrapped(right)
        ):
            kept = right if _side_is_unary_wrapped(left) else left
            kept = _census_collapse_constant_wrappers_text(kept)
            if kept and kept != s:
                return kept

    import re

    for n in unary_names:
        m = re.search(rf"\b{re.escape(n)}\s*\(", s, flags=re.IGNORECASE)
        if not m:
            continue
        start = m.start()
        open_i = m.end() - 1
        depth = 0
        end = None
        for i in range(open_i, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            continue
        inner = s[open_i + 1 : end].strip()
        if not inner:
            continue
        new_s = (s[:start] + inner + s[end + 1 :]).strip()
        new_s = _census_collapse_constant_wrappers_text(new_s)
        if new_s and new_s != s:
            return new_s
    return None


def _census_unwrap_unary_once(skel_key, collapse_ops=None):
    import re

    s = (skel_key or "").strip()
    if not s:
        return None
    ops = [str(o).lower() for o in (collapse_ops or []) if o is not None]
    unary_names = [
        n
        for n in (
            "arctan",
            "arcsin",
            "arccos",
            "sin",
            "cos",
            "tan",
            "exp",
            "log",
            "sqrt",
            "abs",
        )
        if (n in ops) or _census_text_has_unary_op(s, n)
    ]
    for n in unary_names:
        m = re.search(rf"\b{re.escape(n)}\s*\(", s, flags=re.IGNORECASE)
        if not m:
            continue
        start = m.start()
        open_i = m.end() - 1
        depth = 0
        end = None
        for i in range(open_i, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            continue
        inner = s[open_i + 1 : end].strip()
        if not inner:
            continue
        new_s = (s[:start] + inner + s[end + 1 :]).strip()
        new_s = _census_collapse_constant_wrappers_text(new_s)
        if new_s and new_s != s:
            return new_s
    return None


def _census_sibling_strip_skeleton_variants(
    skel_key,
    collapse_ops=None,
    variant_ids=None,
    max_variants=3,
    v2_precondition_mode="xor",
):
    s = (skel_key or "").strip()
    if not s:
        return []
    want = None
    if variant_ids is not None:
        want = {str(v).strip().lower() for v in list(variant_ids) if str(v).strip()}
        if not want:
            want = None
    try:
        max_v = max(1, int(max_variants))
    except Exception:
        max_v = 3

    ops = [str(o).lower() for o in (collapse_ops or []) if o is not None]
    unary_names = [
        n
        for n in (
            "arctan",
            "arcsin",
            "arccos",
            "sin",
            "cos",
            "tan",
            "exp",
            "log",
            "sqrt",
            "abs",
        )
        if (n in ops) or _census_text_has_unary_op(s, n)
    ]

    def _side_is_unary_wrapped(side):
        side_l = str(side or "").lower()
        return any(_census_text_has_unary_op(side_l, n) for n in unary_names)

    out = []
    seen = set()

    def _push(vid, text):
        if want is not None and vid not in want:
            return
        t = (text or "").strip()
        if not t or t in seen:
            return
        seen.add(t)
        out.append((vid, t))

    if want is None or "v1" in want:
        v1 = _census_sibling_strip_skeleton(s, collapse_ops)
        if v1:
            _push("v1", v1)

    if (want is None or "v2" in want) and len(out) < max_v:
        _v2_mode = str(v2_precondition_mode or "xor").strip().lower()
        if _v2_mode not in ("xor", "widen"):
            _v2_mode = "xor"
        parts = _census_split_top_binary_infix(s)
        if parts is not None:
            left, op, right = parts
            left_u = _side_is_unary_wrapped(left)
            right_u = _side_is_unary_wrapped(right)
            if op in ("add", "sub"):
                if _v2_mode == "xor":
                    ok_unary = bool(left_u ^ right_u)
                else:
                    ok_unary = bool(left_u or right_u)
                if ok_unary:
                    wrapped = left if left_u else right
                    wrapped = _census_collapse_constant_wrappers_text(wrapped)
                    peeled = _census_unwrap_unary_once(wrapped, collapse_ops)
                    cand = peeled or wrapped
                    if cand and cand != s:
                        _push("v2", cand)

    if (want is None or "v3" in want) and len(out) < max_v:
        v3 = _census_unwrap_unary_once(s, collapse_ops)
        if v3:
            _push("v3", v3)

    return out[:max_v]


def _census_sibling_strip_variant_absence_reasons(
    skel_key,
    collapse_ops=None,
    variant_ids=None,
    max_variants=3,
    v2_precondition_mode="xor",
):
    generated = _census_sibling_strip_skeleton_variants(
        skel_key,
        collapse_ops=collapse_ops,
        variant_ids=variant_ids,
        max_variants=max_variants,
        v2_precondition_mode=v2_precondition_mode,
    )
    got = {str(vid).strip().lower() for vid, _ in generated}
    got_texts = {(text or "").strip() for _, text in generated if text}
    if variant_ids is not None:
        want = [
            str(v).strip().lower()
            for v in list(variant_ids)
            if str(v).strip()
        ]
    else:
        want = ["v1", "v2", "v3"]
    s = (skel_key or "").strip()
    ops = [str(o).lower() for o in (collapse_ops or []) if o is not None]
    unary_names = [
        n
        for n in (
            "arctan",
            "arcsin",
            "arccos",
            "sin",
            "cos",
            "tan",
            "exp",
            "log",
            "sqrt",
            "abs",
        )
        if (n in ops) or _census_text_has_unary_op(s, n)
    ]

    def _side_is_unary_wrapped(side):
        side_l = str(side or "").lower()
        return any(_census_text_has_unary_op(side_l, n) for n in unary_names)

    reasons = {}
    for vid in want:
        if vid in got:
            continue
        if not s:
            reasons[vid] = "other_named"
            continue
        if vid == "v1":
            v1 = _census_sibling_strip_skeleton(s, collapse_ops)
            reasons[vid] = "other_named" if not v1 else "dedup_vs_v1"
            continue
        if vid == "v2":
            _v2_mode = str(v2_precondition_mode or "xor").strip().lower()
            if _v2_mode not in ("xor", "widen"):
                _v2_mode = "xor"
            parts = _census_split_top_binary_infix(s)
            if parts is None:
                reasons[vid] = (
                    "precondition_v2_xor"
                    if _v2_mode == "xor"
                    else "precondition_v2_no_split"
                )
                continue
            left, op, right = parts
            left_u = _side_is_unary_wrapped(left)
            right_u = _side_is_unary_wrapped(right)
            if op not in ("add", "sub"):
                reasons[vid] = (
                    "precondition_v2_xor"
                    if _v2_mode == "xor"
                    else "precondition_v2_not_addsub"
                )
                continue
            if _v2_mode == "xor":
                if not (left_u ^ right_u):
                    reasons[vid] = "precondition_v2_xor"
                    continue
            else:
                if not (left_u or right_u):
                    reasons[vid] = "precondition_v2_no_unary"
                    continue
            wrapped = left if left_u else right
            wrapped = _census_collapse_constant_wrappers_text(wrapped)
            peeled = _census_unwrap_unary_once(wrapped, collapse_ops)
            cand = (peeled or wrapped or "").strip()
            if not cand or cand == s:
                reasons[vid] = "other_named"
            elif cand in got_texts:
                reasons[vid] = "dedup_vs_v1"
            else:
                reasons[vid] = "other_named"
            continue
        if vid == "v3":
            v3 = _census_unwrap_unary_once(s, collapse_ops)
            if not v3:
                reasons[vid] = "v3_none"
            elif (v3 or "").strip() in got_texts:
                reasons[vid] = "dedup_vs_v1"
            else:
                reasons[vid] = "other_named"
            continue
        reasons[vid] = "other_named"
    return reasons


def _census_linear_xi_indices(skel_key):
    import re

    s = _census_collapse_constant_wrappers_text(skel_key or "")
    if not s:
        return []
    out = list(s)
    for m in re.finditer(
        r"\b(?:arctan|arcsin|arccos|sin|cos|tan|exp|log|sqrt|abs)\s*\(",
        s,
        flags=re.IGNORECASE,
    ):
        open_i = m.end() - 1
        depth = 0
        end = None
        for i in range(open_i, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            continue
        for j in range(m.start(), end + 1):
            out[j] = " "
    flat = "".join(out)
    idxs = []
    for m in re.finditer(r"\bx_(\d+)\b", flat):
        ii = int(m.group(1))
        if ii not in idxs:
            idxs.append(ii)
    return idxs


_ALL_UNARY_OPS = (
    "arctan",
    "arcsin",
    "arccos",
    "sin",
    "cos",
    "tan",
    "exp",
    "log",
    "sqrt",
    "abs",
)


def _blank_unary_regions(s):
    import re

    out = list(s)
    for m in re.finditer(
        r"\b(?:arctan|arcsin|arccos|sin|cos|tan|exp|log|sqrt|abs)\s*\(",
        s,
        flags=re.IGNORECASE,
    ):
        open_i = m.end() - 1
        depth = 0
        end = None
        for i in range(open_i, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            continue
        for j in range(m.start(), end + 1):
            out[j] = " "
    return "".join(out)


def _unary_interiors(s):
    import re

    for m in re.finditer(
        r"\b(arctan|arcsin|arccos|sin|cos|tan|exp|log|sqrt|abs)\s*\(",
        s,
        flags=re.IGNORECASE,
    ):
        op = str(m.group(1) or "").strip().lower()
        open_i = m.end() - 1
        depth = 0
        end = None
        for i in range(open_i, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            continue
        yield op, s[open_i + 1 : end]


def _mul_interiors(s):
    import re

    for m in re.finditer(r"\bmul\s*\(", s, flags=re.IGNORECASE):
        open_i = m.end() - 1
        depth = 0
        end = None
        for i in range(open_i, len(s)):
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            continue
        yield s[open_i + 1 : end]


def _factor_token_to_index(tok, term_names):
    import re

    raw = str(tok or "").strip()
    if not raw:
        return None
    m = re.fullmatch(r"x_(\d+)", raw)
    if m:
        return int(m.group(1))
    names = [str(n) for n in (term_names or []) if n is not None and str(n)]
    for n in sorted(names, key=len, reverse=True):
        if raw == n:
            return names.index(n)
    return None


def _collect_factor_indices(blob, term_names, idxs):
    import re

    text = str(blob or "")
    if not text:
        return
    for m in re.finditer(r"\bx_(\d+)\b", text):
        ii = int(m.group(1))
        if ii not in idxs:
            idxs.append(ii)
    names = [str(n) for n in (term_names or []) if n is not None and str(n)]
    for n in sorted(names, key=len, reverse=True):
        if not n:
            continue
        pat = r"(?<![A-Za-z0-9_])" + re.escape(n) + r"(?![A-Za-z0-9_])"
        if re.search(pat, text):
            ii = names.index(n)
            if ii not in idxs:
                idxs.append(ii)


def _harvest_binary_xi_indices(skel_text, *, binary_mode, term_names=None):
    import re

    s = str(skel_text or "")
    if not s:
        return []
    if str(binary_mode) == "mul_direct":
        s = _blank_unary_regions(s)
    idxs = []
    for interior in _mul_interiors(s):
        _collect_factor_indices(interior, term_names, idxs)

    def _walk_infix(node):
        parts = _census_split_top_binary_infix(node)
        if parts is None:
            return
        left, op, right = parts
        if op == "mul":
            _collect_factor_indices(left, term_names, idxs)
            _collect_factor_indices(right, term_names, idxs)
        _walk_infix(left)
        _walk_infix(right)

    _walk_infix(s)
    for chunk in re.split(r"\s+(?=[+-])", s):
        if "*" not in chunk:
            continue
        for tok in chunk.replace(" ", "").split("*"):
            tok = tok.strip().lstrip("+-")
            if not tok or re.fullmatch(r"\d*\.?\d+(?:[eE][+-]?\d+)?", tok):
                continue
            ii = _factor_token_to_index(tok, term_names)
            if ii is not None and ii not in idxs:
                idxs.append(ii)
    return idxs


def _seed_from_star_products(skel_key, term_names):
    import re

    names = [str(n) for n in (term_names or []) if n is not None and str(n)]
    s = str(skel_key or "").strip()
    if not s or "*" not in s:
        return None
    parts = []
    for chunk in re.split(r"\s+(?=[+-])", s):
        factors = []
        for tok in chunk.replace(" ", "").split("*"):
            tok = tok.strip().lstrip("+-")
            if not tok or re.fullmatch(r"\d*\.?\d+(?:[eE][+-]?\d+)?", tok):
                continue
            ii = _factor_token_to_index(tok, names)
            if ii is not None and 0 <= ii < len(names):
                factors.append(names[ii])
        if factors:
            parts.append("*".join(factors))
    if not parts:
        return None
    return " + ".join(parts)


def _harvest_nested_xi_indices(
    skel_key,
    *,
    mode="off",
    descend_ops="collapse_ops",
    collapse_ops=None,
    binary_mode="off",
    term_names=None,
):
    import re

    mode = str(mode or "off").strip().lower()
    binary_mode = str(binary_mode or "off").strip().lower()
    if binary_mode not in ("mul_direct", "mul_deep"):
        binary_mode = "off"
    if mode not in ("direct", "deep") and binary_mode == "off":
        return []
    s = _census_collapse_constant_wrappers_text(skel_key or "")
    if not s:
        return []
    idxs = []
    if mode in ("direct", "deep"):
        descend = str(descend_ops or "collapse_ops").strip().lower()
        if descend not in ("collapse_ops", "all_unary"):
            descend = "collapse_ops"
        if descend == "all_unary":
            allow_ops = set(_ALL_UNARY_OPS)
        else:
            allow_ops = set()
            for op in collapse_ops or []:
                name = str(op or "").strip().lower()
                if name and name != "constant":
                    allow_ops.add(name)
        if not allow_ops:
            if binary_mode == "off":
                return []
        else:
            for op, interior in _unary_interiors(s):
                if op not in allow_ops:
                    continue
                blob = interior if mode == "deep" else _blank_unary_regions(interior)
                for m in re.finditer(r"\bx_(\d+)\b", blob):
                    ii = int(m.group(1))
                    if ii not in idxs:
                        idxs.append(ii)
    if binary_mode in ("mul_direct", "mul_deep"):
        for ii in _harvest_binary_xi_indices(
            s, binary_mode=binary_mode, term_names=term_names
        ):
            if ii not in idxs:
                idxs.append(ii)
    return idxs


def _apply_harvest_to_support_seed(
    skel_key,
    support,
    seed_expr,
    term_names,
    allow_set,
    *,
    mode="off",
    descend_ops="collapse_ops",
    collapse_ops=None,
    binary_mode="off",
):
    names = [str(n) for n in (term_names or []) if n is not None and str(n)]
    allow = set(allow_set or [])
    harvested = []
    for ii in _harvest_nested_xi_indices(
        skel_key,
        mode=mode,
        descend_ops=descend_ops,
        collapse_ops=collapse_ops,
        binary_mode=binary_mode,
        term_names=names,
    ):
        if 0 <= ii < len(names):
            t = names[ii]
            if t in allow and t not in harvested:
                harvested.append(t)
    support_out = list(support or [])
    extra = []
    for t in harvested:
        if t not in support_out:
            support_out.append(t)
            extra.append(t)
    seed_out = seed_expr
    if extra:
        add = " + ".join(extra)
        if seed_out:
            seed_out = f"({seed_out})+({add})"
        else:
            seed_out = add
    return support_out, seed_out, harvested


def _census_skel_to_term_support(skel_key, term_names):
    names = [str(n) for n in (term_names or []) if n is not None and str(n)]
    if not names:
        return []
    support = []
    for ii in _census_linear_xi_indices(skel_key):
        if 0 <= ii < len(names):
            t = names[ii]
            if t not in support:
                support.append(t)
    return support


def _census_skel_to_seed_expr(skel_key, term_names):
    names = [str(n) for n in (term_names or []) if n is not None and str(n)]
    s = _census_collapse_constant_wrappers_text(skel_key or "")
    if not s or not names:
        return None

    def _xi_to_term(tok):
        import re

        m = re.fullmatch(r"x_(\d+)", str(tok).strip())
        if not m:
            return None
        ii = int(m.group(1))
        if 0 <= ii < len(names):
            return names[ii]
        return None

    def _conv(node):
        node = (node or "").strip()
        if not node:
            return None
        if node == "CONSTANT":
            return None
        t = _xi_to_term(node)
        if t is not None:
            return t
        parts = _census_split_top_binary_infix(node)
        if parts is None:
            return _xi_to_term(node)
        left, op, right = parts
        lc = _conv(left)
        rc = _conv(right)
        if op == "mul":
            if lc is None:
                return rc
            if rc is None:
                return lc
            return f"({lc})*({rc})"
        if op == "add":
            if lc is None:
                return rc
            if rc is None:
                return lc
            return f"({lc})+({rc})"
        if op == "sub":
            if lc is None and rc is not None:
                return f"-({rc})"
            if rc is None:
                return lc
            return f"({lc})-({rc})"
        return None

    return _conv(s)


def skeleton_key_from_hyp_tensor(env, hyp_tensor, eos_index):
    try:
        tokens = hyp_tensor.cpu().tolist() if hasattr(hyp_tensor, "cpu") else list(hyp_tensor)
    except Exception:
        return None
    body = tokens
    if body and body[0] == eos_index:
        body = body[1:]
    if not body:
        return None
    try:
        tree = env.idx_to_infix(body, is_float=False, str_array=False)
    except Exception:
        return None
    return skeleton_key_from_tree(env, tree)


def skeleton_family_key_from_hyp_tensor(env, hyp_tensor, eos_index, mode):
    try:
        tokens = hyp_tensor.cpu().tolist() if hasattr(hyp_tensor, "cpu") else list(hyp_tensor)
    except Exception:
        return None
    body = tokens
    if body and body[0] == eos_index:
        body = body[1:]
    if not body:
        return None
    try:
        tree = env.idx_to_infix(body, is_float=False, str_array=False)
    except Exception:
        return None
    return skeleton_family_key(env, tree, mode)


def first_body_token_id(hyp_tensor, eos_index):
    try:
        tokens = hyp_tensor.cpu().tolist() if hasattr(hyp_tensor, "cpu") else list(hyp_tensor)
    except Exception:
        return None
    body = tokens
    if body and body[0] == eos_index:
        body = body[1:]
    if not body:
        return None
    return int(body[0])


def body_token_id_set(hyp_tensor, eos_index):
    try:
        tokens = hyp_tensor.cpu().tolist() if hasattr(hyp_tensor, "cpu") else list(hyp_tensor)
    except Exception:
        return set()
    body = list(tokens)
    if body and body[0] == eos_index:
        body = body[1:]
    if body and body[-1] == eos_index:
        body = body[:-1]
    return {int(t) for t in body}


class SkeletonAwareBeamHypotheses(BeamHypotheses):

    def __init__(
        self, n_hyp, max_len, length_penalty, early_stopping, max_per_skeleton=1
    ):
        super(SkeletonAwareBeamHypotheses, self).__init__(
            n_hyp, max_len, length_penalty, early_stopping
        )
        self.max_per_skeleton = int(max_per_skeleton)
        self.skeleton_keys = []
        self.skeleton_counts = {}
        self._invalid_counter = 0

    def _recompute_worst(self):
        if not self.hyp:
            self.worst_score = 1e9
        else:
            self.worst_score = min(s for s, _ in self.hyp)

    def _evict_index(self, idx):
        _score, _hyp = self.hyp.pop(idx)
        key = self.skeleton_keys.pop(idx)
        self.skeleton_counts[key] = self.skeleton_counts.get(key, 1) - 1
        if self.skeleton_counts[key] <= 0:
            del self.skeleton_counts[key]
        self._recompute_worst()

    def add(self, hyp, sum_logprobs, skeleton_key=None):
        score = sum_logprobs / len(hyp) ** self.length_penalty
        if skeleton_key is None:
            skeleton_key = "__invalid_{}".format(self._invalid_counter)
            self._invalid_counter += 1

        count = self.skeleton_counts.get(skeleton_key, 0)

        if count >= self.max_per_skeleton:
            same_idxs = [
                i for i, k in enumerate(self.skeleton_keys) if k == skeleton_key
            ]
            if not same_idxs:
                return False
            worst_same_idx = min(same_idxs, key=lambda i: self.hyp[i][0])
            if score <= self.hyp[worst_same_idx][0]:
                return False
            self.hyp[worst_same_idx] = (score, hyp)
            self.skeleton_keys[worst_same_idx] = skeleton_key
            self._recompute_worst()
            return True

        if len(self) < self.n_hyp or score > self.worst_score:
            self.hyp.append((score, hyp))
            self.skeleton_keys.append(skeleton_key)
            self.skeleton_counts[skeleton_key] = count + 1
            if len(self) > self.n_hyp:
                worst_idx = min(range(len(self.hyp)), key=lambda i: self.hyp[i][0])
                self._evict_index(worst_idx)
            else:
                self._recompute_worst()
            return True
        return False


def top_k_top_p_filtering(
    logits: torch.FloatTensor,
    top_k: int = 0,
    top_p: float = 1.0,
    filter_value: float = -float("Inf"),
    min_tokens_to_keep: int = 1,
) -> torch.FloatTensor:
    if top_k > 0:
        logits = TopKLogitsWarper(
            top_k=top_k,
            filter_value=filter_value,
            min_tokens_to_keep=min_tokens_to_keep,
        )(None, logits)

    if 0 <= top_p <= 1.0:
        logits = TopPLogitsWarper(top_p=top_p, min_tokens_to_keep=min_tokens_to_keep)(
            None, logits
        )

    return logits


class LogitsWarper:

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        raise NotImplementedError(
            f"{self.__class__} is an abstract class. Only classes inheriting this class can be called."
        )


class TopKLogitsWarper(LogitsWarper):

    def __init__(
        self,
        top_k: int,
        filter_value: float = -float("Inf"),
        min_tokens_to_keep: int = 1,
    ):
        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(
                f"`top_k` has to be a strictly positive integer, but is {top_k}"
            )

        self.top_k = top_k
        self.filter_value = filter_value
        self.min_tokens_to_keep = min_tokens_to_keep

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        top_k = min(
            max(self.top_k, self.min_tokens_to_keep), scores.size(-1)
        )
        indices_to_remove = scores < torch.topk(scores, top_k)[0][..., -1, None]
        scores = scores.masked_fill(indices_to_remove, self.filter_value)
        return scores


class TopPLogitsWarper(LogitsWarper):

    def __init__(
        self,
        top_p: float,
        filter_value: float = -float("Inf"),
        min_tokens_to_keep: int = 1,
    ):
        top_p = float(top_p)
        if top_p < 0 or top_p > 1.0:
            raise ValueError(f"`top_p` has to be a float > 0 and < 1, but is {top_p}")

        self.top_p = top_p
        self.filter_value = filter_value
        self.min_tokens_to_keep = min_tokens_to_keep

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        sorted_logits, sorted_indices = torch.sort(scores, descending=True)
        cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)

        sorted_indices_to_remove = cumulative_probs > self.top_p
        if self.min_tokens_to_keep > 1:
            sorted_indices_to_remove[..., : self.min_tokens_to_keep - 1] = 0
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0

        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        scores = scores.masked_fill(indices_to_remove, self.filter_value)
        return scores
