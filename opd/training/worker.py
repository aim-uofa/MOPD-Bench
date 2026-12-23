"""External-teacher OPD implemented without modifying PPO's method branches."""

import time
from dataclasses import fields
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.device import get_torch_device
from verl.utils.fsdp_utils import (
    fsdp_version,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
)
from verl.workers.fsdp_workers import ActorRolloutRefWorker

from opd.methods import DistillationBatch, get_method, load_method_plugin
from opd.scoring import extract_features, extract_student_features, response_logits, validate_tokenizers


class OPDWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        self.opd_config = OmegaConf.to_container(self.config.opd, resolve=True)
        for plugin in self.opd_config.get("plugins", []):
            load_method_plugin(plugin)
        self.method = get_method(self.opd_config["method"], self.opd_config["method_config"])
        self._checked_requirements()
        self.teacher = None
        self.reference = None
        self._teacher_cache = {}
        self._active_teacher_path = None
        if self.opd_config.get("evaluation_only", False):
            return
        self.teacher = self._load_frozen(self.opd_config["teacher_path"])
        self._active_teacher_path = str(Path(self.opd_config["teacher_path"]).resolve())
        self._teacher_cache[self._active_teacher_path] = self.teacher
        if "reference_log_probs" in self.method.requirements:
            ref_path = self.opd_config["reference_path"]
            if Path(ref_path).resolve() == Path(self.opd_config["teacher_path"]).resolve():
                self.reference = self.teacher
            else:
                self.reference = self._load_frozen(ref_path)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def select_domain(self, teacher_path, response_length, prompt_length, seed):
        """Switch frozen teachers, leaving actor, optimizer and scheduler intact.

        Reference FSDP uses CPU parameter offload. Inactive teachers remain
        cached in host memory; they are not reloaded from disk each cycle.
        """
        path = str(Path(teacher_path).resolve())
        if path not in self._teacher_cache:
            self._teacher_cache[path] = self._load_frozen(path)
        self.teacher = self._teacher_cache[path]
        self._active_teacher_path = path
        self.config.rollout.response_length = int(response_length)
        self.config.rollout.prompt_length = int(prompt_length)
        self.rollout.config.response_length = int(response_length)
        self.rollout.config.prompt_length = int(prompt_length)
        self.rollout.sampling_params.max_tokens = int(response_length)
        self.rollout.sampling_params.seed = int(seed)
        return {"teacher": path, "cached_teachers": len(self._teacher_cache)}

    def _load_frozen(self, path):
        from verl.utils import hf_tokenizer

        validate_tokenizers(self.tokenizer, hf_tokenizer(path))
        preserved = self.tokenizer, self.processor, self.generation_config
        fsdp_config = OmegaConf.create(OmegaConf.to_container(self.config.ref.fsdp_config, resolve=True))
        # Match actor master weights as well as BF16 forward precision. Qwen3.5
        # checkpoints contain FP32 recurrent parameters; loading a frozen model
        # entirely in BF16 would quantize them and create a false self-teacher gap.
        fsdp_config.model_dtype = self.config.actor.fsdp_config.get("model_dtype") or "float32"
        model = self._build_model_optimizer(
            model_path=path,
            fsdp_config=fsdp_config,
            optim_config=None,
            override_model_config={},
            use_remove_padding=False,
            use_fused_kernels=False,
            role="ref",
        )[0]
        self.tokenizer, self.processor, self.generation_config = preserved
        model.requires_grad_(False)
        model.eval()
        return model

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_validation(self, prompts: DataProto):
        """Validate the live student, then restore training decoding/RNG settings."""
        import numpy as np

        settings = prompts.meta_info["validation_settings"]
        configs = [self.config.rollout, self.rollout.config]
        previous = [(cfg.response_length, cfg.prompt_length, cfg.val_kwargs.temperature) for cfg in configs]
        max_tokens = self.rollout.sampling_params.max_tokens
        manager = self.rollout_sharding_manager
        gen_rng = manager.gen_random_states.clone() if manager.gen_random_states is not None else None
        try:
            for cfg in configs:
                cfg.response_length, cfg.prompt_length = settings["response_length"], settings["prompt_length"]
                cfg.val_kwargs.temperature = settings["temperature"]
            self.rollout.sampling_params.max_tokens = settings["response_length"]
            with torch.random.fork_rng(devices=[get_torch_device().current_device()]):
                result = super().generate_sequences(prompts)
            # Avoid shipping padded 32K response tensors/logprobs to the driver.
            tokens = np.empty(len(result), dtype=object)
            for i, length in enumerate(result.non_tensor_batch["generated_tokens"]):
                tokens[i] = result.batch["responses"][i, :int(length)].tolist()
            return DataProto.from_dict(non_tensors={"response_token_ids": tokens,
                "finish_reason": result.non_tensor_batch["finish_reason"]})
        finally:
            for cfg, (response, prompt, temperature) in zip(configs, previous):
                cfg.response_length, cfg.prompt_length, cfg.val_kwargs.temperature = response, prompt, temperature
            self.rollout.sampling_params.max_tokens = max_tokens
            manager.gen_random_states = gen_rng

    def _forward(self, model, tensors):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return response_logits(model, tensors, self.config.rollout.temperature)

    def _extract(self, logits, labels, **kwargs):
        return extract_features(logits, labels, chunk_size=self.opd_config.get("token_chunk_size", 64), **kwargs)

    def _checked_requirements(self):
        req = self.method.requirements
        unknown = req - {field.name for field in fields(DistillationBatch)}
        if unknown:
            raise ValueError(f"Unsupported distillation features: {sorted(unknown)}")
        if "old_student_full_log_probs" in req:
            raise ValueError("old_student_full_log_probs is not streamed by the shared worker; use detached_baseline for a full old-student KL baseline")
        return req

    def _load_actor(self, optimizer=False):
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.actor_module_fsdp)
        if optimizer and self._is_offload_optimizer:
            load_fsdp_optimizer(self.actor_optimizer, device_id=get_torch_device().current_device())

    def _offload_actor(self, optimizer=False):
        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.actor_module_fsdp)
        if optimizer and self._is_offload_optimizer:
            offload_fsdp_optimizer(self.actor_optimizer)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def score_batch(self, data: DataProto):
        """One old-student and one teacher forward per turn; compact RPC output."""
        req = self._checked_requirements()
        self._load_actor()
        self.actor_module_fsdp.eval()
        student_support = bool(req & {"student_on_student_topk", "old_student_topk_log_probs", "teacher_on_student_topk", "student_topk_ids"})
        teacher_support = bool(req & {"student_on_teacher_topk", "teacher_topk_log_probs", "teacher_topk_ids"})
        k = self.opd_config["top_k"]
        result = {}
        times = {"time/student_scoring": 0.0, "time/teacher_scoring": 0.0, "time/reference_scoring": 0.0}
        try:
            with torch.no_grad():
                for i in range(len(data)):
                    mb = data[i:i+1].batch.to(get_torch_device().current_device())
                    started = time.perf_counter()
                    old_logits = self._forward(self.actor_module_fsdp, mb)
                    old = self._extract(old_logits, mb["responses"], top_k=k if student_support else None)
                    if "detached_baseline" not in req:
                        del old_logits
                    torch.cuda.synchronize()
                    times["time/student_scoring"] += time.perf_counter() - started
                    row = {"old_log_probs": old["sampled_log_probs"]}
                    ids = old.get("topk_ids")
                    if student_support:
                        row.update(student_topk_ids=ids, old_student_topk_log_probs=old["topk_log_probs"])
                    started = time.perf_counter()
                    teacher_logits = self._forward(self.teacher, mb)
                    teacher = self._extract(teacher_logits, mb["responses"], top_k=k if teacher_support else None, query_ids=ids, entropy="teacher_entropy" in req)
                    if "detached_baseline" in req:
                        baselines = []
                        chunk = self.opd_config.get("token_chunk_size", 64)
                        for start in range(0, old_logits.shape[1], chunk):
                            logp = old_logits[:, start:start+chunk].float().log_softmax(-1)
                            logq = teacher_logits[:, start:start+chunk].float().log_softmax(-1)
                            baselines.append(-(logp.exp() * (logp-logq)).sum(-1))
                        row["detached_baseline"] = torch.cat(baselines, dim=1)
                        del old_logits
                    del teacher_logits
                    torch.cuda.synchronize()
                    times["time/teacher_scoring"] += time.perf_counter() - started
                    row["teacher_log_probs"] = teacher["sampled_log_probs"]
                    if teacher_support:
                        row.update(teacher_topk_ids=teacher["topk_ids"], teacher_topk_log_probs=teacher["topk_log_probs"])
                    if student_support:
                        row["teacher_on_student_topk"] = teacher["queried_log_probs"]
                    if "teacher_entropy" in req:
                        row["teacher_entropy"] = teacher["entropy"]
                    if self.reference is not None:
                        started = time.perf_counter()
                        if self.reference is self.teacher:
                            row["reference_log_probs"] = teacher["sampled_log_probs"]
                        else:
                            ref = self._extract(self._forward(self.reference, mb), mb["responses"])
                            row["reference_log_probs"] = ref["sampled_log_probs"]
                        torch.cuda.synchronize()
                        times["time/reference_scoring"] += time.perf_counter() - started
                    for key, value in row.items():
                        result.setdefault(key, []).append(value.detach().cpu())
            self._maximum_metrics(times)
            return DataProto.from_dict(tensors={key: torch.cat(values) for key, values in result.items()}, meta_info={"scoring_metrics": times})
        finally:
            if self.world_size > 1 and fsdp_version(self.actor_module_fsdp) == 1:
                handle = self.actor_module_fsdp._handle
                if handle is not None:
                    handle.reshard(True)
            self._offload_actor()

    def _maximum_metrics(self, metrics):
        """DataProto keeps rank 0 metadata; make critical-path metrics global."""
        if dist.is_initialized() and self.world_size > 1:
            keys = sorted(metrics)
            values = torch.tensor([metrics[key] for key in keys], dtype=torch.float64,
                                  device=get_torch_device().current_device())
            dist.all_reduce(values, op=dist.ReduceOp.MAX)
            metrics.update(zip(keys, values.cpu().tolist()))

    def _full_distribution_loss(self, student_logits, teacher_logits, mb, valid_fields):
        """Checkpoint vocabulary reductions; retain only BF16 logits between chunks.

        This avoids concatenating an entire response's FP32 teacher/student
        distributions, and performs one model backward for the microbatch.
        """
        from torch.utils.checkpoint import checkpoint
        from opd.methods import LossOutput

        chunks = []
        metric_totals = {}
        chunk_size = self.opd_config.get("token_chunk_size", 64)
        for start in range(0, student_logits.shape[1], chunk_size):
            stop = start + chunk_size
            cached = {key: mb[key][:, start:stop] for key in valid_fields if key in mb}
            cached["mask"] = mb["response_mask"][:, start:stop].bool()
            labels = mb["responses"][:, start:stop]
            chunk_metrics = {}

            def loss_chunk(student_chunk, teacher_chunk, *, values=cached, targets=labels, diagnostics=chunk_metrics):
                values = dict(values)
                p = student_chunk.float().log_softmax(-1)
                q = teacher_chunk.float().log_softmax(-1) if teacher_chunk is not None else None
                sampled = p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                values.setdefault("old_log_probs", sampled.detach())
                if q is not None:
                    values.setdefault("teacher_log_probs", q.gather(-1, targets.unsqueeze(-1)).squeeze(-1))
                values.update(student_log_probs=sampled, student_full_log_probs=p, teacher_full_log_probs=q)
                for name, ids_name in (("student_on_teacher_topk", "teacher_topk_ids"),
                                       ("student_on_student_topk", "student_topk_ids")):
                    if name in self.method.requirements:
                        values[name] = p.gather(-1, values[ids_name])
                output = self.method.loss(DistillationBatch(**values))
                # Non-reentrant checkpoint recomputation must not accumulate
                # diagnostics twice. Method.loss already detaches metrics.
                if not diagnostics:
                    diagnostics.update(output.metrics)
                return output.token_loss

            teacher_chunk = teacher_logits[:, start:stop] if teacher_logits is not None else None
            chunks.append(checkpoint(loss_chunk, student_logits[:, start:stop], teacher_chunk, use_reentrant=False))
            if chunk_metrics:
                n = cached["mask"].sum().item()
                for key, value in chunk_metrics.items():
                    if isinstance(value, torch.Tensor):
                        value = value.detach().float().mean().item()
                    if isinstance(value, (int, float)):
                        metric_totals[key] = metric_totals.get(key, 0.0) + float(value) * n
        if metric_totals:
            count = mb["response_mask"].sum().clamp_min(1).item()
            metric_totals = {key: value / count for key, value in metric_totals.items()}
        return LossOutput(token_loss=torch.cat(chunks, dim=1), metrics=metric_totals)

    def _microbatch_loss(self, mb, req, valid_fields):
        """Extension point for optional supervision; the default path is unchanged."""
        teacher_logits = None
        teacher_seconds = 0.0
        if "teacher_full_log_probs" in req:
            teacher_started = time.perf_counter()
            with torch.no_grad():
                teacher_logits = self._forward(self.teacher, mb)
            torch.cuda.synchronize()
            teacher_seconds = time.perf_counter() - teacher_started
        student_logits = self._forward(self.actor_module_fsdp, mb)
        if req & {"student_full_log_probs", "teacher_full_log_probs"}:
            output = self._full_distribution_loss(student_logits, teacher_logits, mb, valid_fields)
        else:
            current = extract_student_features(
                student_logits, mb["responses"],
                teacher_topk_ids=mb.get("teacher_topk_ids") if "student_on_teacher_topk" in req else None,
                student_topk_ids=mb.get("student_topk_ids") if "student_on_student_topk" in req else None,
                chunk_size=self.opd_config.get("token_chunk_size", 64),
            )
            values = {key: mb[key] for key in valid_fields if key in mb}
            values.update(current, mask=mb["response_mask"].bool())
            output = self.method.loss(DistillationBatch(**values))
        return output, teacher_seconds

    def _optimizer_step(self):
        grad_norm = self.actor_module_fsdp.clip_grad_norm_(self.config.actor.grad_clip)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("Non-finite OPD gradient; optimizer was not stepped")
        self.actor_optimizer.step()
        return grad_norm

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_opd(self, data: DataProto):
        """Exactly one optimizer update over the full collected rollout batch.

        FSDP averages rank gradients. Scaling by world_size / global token count
        makes unequal sequence lengths and padded rank rows contribute correctly.
        """
        req = self._checked_requirements()
        self._load_actor(optimizer=True)
        self.actor_module_fsdp.train()
        valid_fields = {field.name for field in fields(DistillationBatch)}
        count = data.batch["response_mask"].sum().to(get_torch_device().current_device()).float()
        dist.all_reduce(count)
        if count.item() <= 0:
            self._offload_actor(optimizer=True)
            raise ValueError("Cannot update from a batch without generated tokens")
        scale = dist.get_world_size() / count
        metrics = {}
        loss_sum = torch.zeros((), device=get_torch_device().current_device())
        teacher_seconds = 0.0
        started = time.perf_counter()
        self.actor_optimizer.zero_grad(set_to_none=True)
        try:
            for i in range(len(data)):
                mb = data[i:i+1].batch.to(get_torch_device().current_device())
                output, elapsed = self._microbatch_loss(mb, req, valid_fields)
                teacher_seconds += elapsed
                token_loss = output.token_loss * mb["response_mask"]
                if not torch.isfinite(token_loss).all():
                    raise FloatingPointError("Non-finite OPD token loss")
                loss = token_loss.sum() * scale
                loss.backward()
                loss_sum += token_loss.detach().sum()
                n = mb["response_mask"].sum().item()
                for key, value in output.metrics.items():
                    if isinstance(value, torch.Tensor):
                        value = value.detach().float().mean().item()
                    if isinstance(value, (int, float)):
                        metrics[key] = metrics.get(key, 0.0) + float(value) * n
            grad_norm = self._optimizer_step()
            self.actor_lr_scheduler.step()
            optimizer_steps = [int(state["step"].item()) if isinstance(state["step"], torch.Tensor) else int(state["step"])
                               for state in self.actor_optimizer.state.values() if "step" in state]
            dist.all_reduce(loss_sum)
            for key in sorted(metrics):
                total = torch.tensor(metrics[key], device=count.device, dtype=torch.float64)
                dist.all_reduce(total)
                metrics[key] = (total / count).item()
            torch.cuda.synchronize()
            cost_metrics = {"time/update": time.perf_counter() - started,
                            "time/teacher_in_update": teacher_seconds,
                            "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024**3}
            self._maximum_metrics(cost_metrics)
            metrics.update({
                "loss": (loss_sum / count).item(),
                "grad_norm": grad_norm.item(),
                "valid_tokens": count.item(),
                "optimizer_updates": 1,
                "optimizer_step": max(optimizer_steps) if optimizer_steps else 0,
                "lr": self.actor_lr_scheduler.get_last_lr()[0],
                **cost_metrics,
            })
            return DataProto(meta_info={"metrics": metrics})
        finally:
            self.actor_optimizer.zero_grad(set_to_none=True)
            self._offload_actor(optimizer=True)
