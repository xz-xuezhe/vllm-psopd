# SPDX-License-Identifier: Apache-2.0
"""vLLM-based hybrid rollout for PSOPD (Principled Speculative On-Policy Distillation).

Replaces the naive ``hybrid_rollout()`` with vLLM's optimized speculative
decoding pipeline.  The student model runs as the draft model, the teacher
as the target.  Per-token intervention decisions are handled by vLLM's
rejection sampler running in ``intervention_mode``.  Full teacher logits are
cached during the rollout so the Trainer can compute the asymmetric KL loss
without re-running the teacher forward.

Usage inside PSOPDTrainer::

    from vllm import LLM

    # Init once in __init__
    self._vllm = LLM(
        model=teacher_name_or_path,
        speculative_config={
            "model": student_name_or_path,
            "num_speculative_tokens": 1,
            "method": "draft_model",
            "intervention_mode": True,
            "intervention_k": 1.0,
            "return_intervention_info": True,
            "draft_sample_method": "probabilistic",
        },
        enforce_eager=True,         # no CUDA graphs during training
        gpu_memory_utilization=0.85,
    )

    # In training_step, replace hybrid_rollout() with:
    rollout = vllm_intervention_rollout(
        vllm=self._vllm,
        prompts=prompts,
        prompt_attention_mask=prompt_attn,
        tokenizer=self.processing_class,
        max_new_tokens=self.max_new_tokens,
        temperature=self.temperature,
        eos_token_id=self._eos_token_id,
    )

    # In compute_loss, use cached teacher_logits:
    teacher_logits = inputs["teacher_logits"].to(device)
    # ... F.kl_div(student_logits, teacher_logits) ...

    # After optimizer.step():
    self._vllm.reload_draft_weights(self.model.state_dict())
"""
from __future__ import annotations

from typing import Any

import torch


def vllm_intervention_rollout(
    *,
    vllm: Any,  # vllm.LLM
    prompts: torch.Tensor,
    prompt_attention_mask: torch.Tensor,
    tokenizer: Any,
    max_new_tokens: int,
    temperature: float,
    eos_token_id: int,
    pad_token_id: int | None = None,
    intervene_coef: float = 1.0,
) -> dict[str, Any]:
    """Run intervention-based rollout using vLLM.

    Args:
        vllm: An initialized ``vllm.LLM`` instance with
            ``intervention_mode=True`` and ``return_intervention_info=True``.
        prompts: [B, prompt_len] input token ids, left-padded.
        prompt_attention_mask: [B, prompt_len] attention mask.
        tokenizer: HuggingFace tokenizer for decoding prompts to text.
        max_new_tokens: Maximum number of new tokens to generate.
        temperature: Sampling temperature.
        eos_token_id: EOS token id for stopping generation.
        pad_token_id: PAD token id (defaults to eos_token_id).
        intervene_coef: Per-step intervention coefficient override.

    Returns:
        A dict with keys matching the format expected by PSOPDTrainer:
        - ``input_ids`` [B, max_total_len] — prompt + generated tokens
        - ``attention_mask`` [B, max_total_len]
        - ``labels`` [B, max_total_len] — prompt portion masked to -100
        - ``source_mask`` [B, max_gen_len] — 0=teacher, 1=student, -1=pad
        - ``teacher_logits`` [B, max_gen_len, V] — teacher logits at
          generated positions
        - ``intervene_count`` — total number of teacher-injected tokens
        - ``accepted_count`` — total number of student-sampled tokens kept
    """
    if pad_token_id is None:
        pad_token_id = eos_token_id

    # Update dynamic intervention coefficient.
    if intervene_coef != 1.0:
        vllm.set_intervention_k(intervene_coef)

    # Decode prompts to text strings for vLLM.generate().
    prompt_texts: list[str] = []
    prompt_lens: list[int] = []
    for i in range(prompts.size(0)):
        # Find the actual prompt length (skip left-padding).
        mask = prompt_attention_mask[i].bool()
        prompt_len = int(mask.sum().item())
        prompt_lens.append(prompt_len)
        prompt_ids = prompts[i, -prompt_len:]  # rightmost non-padded tokens
        prompt_texts.append(tokenizer.decode(prompt_ids, skip_special_tokens=False))

    # Run vLLM generate with intervention mode.
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_new_tokens,
        stop_token_ids=[eos_token_id],
    )
    outputs = vllm.generate(prompts=prompt_texts, sampling_params=sampling_params)

    # Convert vLLM outputs to the batch dict format.
    return _vllm_outputs_to_rollout_dict(
        outputs=outputs,
        prompt_lens=prompt_lens,
        pad_token_id=pad_token_id,
    )


def _vllm_outputs_to_rollout_dict(
    *,
    outputs: list[Any],  # list[vllm.RequestOutput]
    prompt_lens: list[int],
    pad_token_id: int,
) -> dict[str, Any]:
    """Convert vLLM RequestOutput list to PSOPDTrainer-compatible dict."""
    batch_size = len(outputs)
    max_gen_len = 0
    max_total_len = 0

    # First pass: determine max lengths.
    per_req: list[dict[str, Any]] = []
    for i, output in enumerate(outputs):
        gen_token_ids = list(output.outputs[0].token_ids)
        gen_len = len(gen_token_ids)
        total_len = prompt_lens[i] + gen_len
        max_gen_len = max(max_gen_len, gen_len)
        max_total_len = max(max_total_len, total_len)

        # Extract intervention info from vLLM output.
        token_sources = []
        teacher_logits_list = []
        if hasattr(output, "token_sources") and output.token_sources is not None:
            token_sources = list(output.token_sources)
        if hasattr(output, "teacher_logits") and output.teacher_logits is not None:
            teacher_logits_list = output.teacher_logits  # numpy array [gen_len, V]

        per_req.append({
            "gen_token_ids": gen_token_ids,
            "gen_len": gen_len,
            "total_len": total_len,
            "token_sources": token_sources,
            "teacher_logits": teacher_logits_list,
        })

    # Infer vocab size from first non-empty teacher_logits.
    vocab_size = 0
    for r in per_req:
        if len(r["teacher_logits"]) > 0:
            vocab_size = int(r["teacher_logits"].shape[-1])
            break

    # Second pass: build padded tensors.
    input_ids = torch.full(
        (batch_size, max_total_len), pad_token_id, dtype=torch.long
    )
    attention_mask = torch.zeros(batch_size, max_total_len, dtype=torch.long)
    labels = torch.full(
        (batch_size, max_total_len), -100, dtype=torch.long
    )
    source_mask = torch.full(
        (batch_size, max_gen_len), -1, dtype=torch.int32
    )
    teacher_logits = torch.zeros(
        (batch_size, max_gen_len, vocab_size), dtype=torch.float32
    ) if vocab_size > 0 else torch.zeros(1)

    intervene_count = 0
    accepted_count = 0

    for i, req in enumerate(per_req):
        p_len = prompt_lens[i]
        g_len = req["gen_len"]

        # Prompt portion: the caller should restore prompt tokens.
        # We leave this to the trainer which has access to the original
        # prompts tensor.

        # Generated portion.
        offset = max_total_len - req["total_len"]
        for j, tid in enumerate(req["gen_token_ids"]):
            gen_pos = offset + p_len + j
            input_ids[i, gen_pos] = tid
            attention_mask[i, gen_pos] = 1
            labels[i, gen_pos] = tid

        # Source mask.
        if len(req["token_sources"]) > 0:
            for j, src in enumerate(req["token_sources"]):
                if j < max_gen_len:
                    source_mask[i, j] = int(src)

        # Teacher logits.
        if len(req["teacher_logits"]) > 0 and vocab_size > 0:
            tlog = req["teacher_logits"]  # [gen_len, V]
            actual_len = min(g_len, max_gen_len, tlog.shape[0])
            teacher_logits[i, :actual_len, :] = torch.from_numpy(
                tlog[:actual_len, :]
            )

    # Fix: recount from source_mask.
    intervene_count = int((source_mask == 0).sum().item())
    accepted_count = int((source_mask == 1).sum().item())

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "source_mask": source_mask,
        "teacher_logits": teacher_logits,
        "intervene_count": torch.tensor(intervene_count),
        "accepted_count": torch.tensor(accepted_count),
    }


# For reference: the weight-sync call to add in PSOPDTrainer after optimizer.step().
def sync_student_to_vllm(vllm: Any, student_model: torch.nn.Module) -> None:
    """Copy updated student weights into vLLM's draft model via direct GPU copy.

    Call this after ``optimizer.step()`` in the training loop.
    Zero serialization, zero file I/O. ~milliseconds for any model size.

    Args:
        vllm: The ``vllm.LLM`` instance (must use uniproc executor).
        student_model: The trainer's student model (with updated weights).
    """
    vllm.reload_draft_weights(student_model.state_dict())
