"""Optional native-MOPD worker; legacy workers never allocate these resources.

All frozen teachers use the existing FSDP/CPU-offload loader. They score the
same student trajectories sequentially; only compact targets cross Ray RPC.
"""

from pathlib import Path
import time

import torch
import torch.distributed as dist

from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.device import get_torch_device
from verl.utils.fsdp_utils import fsdp_version
from opd.methods import DistillationBatch
from opd.scoring import extract_student_features
from opd.scoring.multi_teacher import (
    centered_displacement, expert_align, latent_rewards, mixed_log_target, trust_weights,
)
from opd.scoring.representations import (
    decoder_backbone, representation_mask, representation_penalty, selected_representations,
)
from opd.training.native_mopd import POOL_METHODS
from opd.training.worker import OPDWorker


def sum_across_ranks(value):
    if dist.is_initialized():
        dist.all_reduce(value)
    return value


def reward_scale(rewards, mask):
    """One domain-pure global batch, unbiased sample std, without mean removal."""
    valid = rewards[mask.bool()].double()
    statistics = torch.stack([valid.sum(), valid.square().sum(), valid.new_tensor(valid.numel())])
    sum_across_ranks(statistics)
    total, squares, count = statistics.unbind()
    if count < 2:
        return rewards.new_tensor(1.0)
    variance = ((squares - total.square() / count) / (count - 1)).clamp_min(0)
    return variance.sqrt().clamp_min(1e-6).to(rewards.dtype)


class NativeMOPDWorker(OPDWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        if not self.config.opd.get("native_mopd"):
            raise ValueError("Native MOPD methods must use scripts/mopd.sh train with explicit routes")
        super().init_model()
        self.native = self.opd_config["native_mopd"]
        self.pool_paths = self.native["teacher_pool"]
        self.teacher_updates = {path: 0 for path in self.pool_paths}
        self.scales = None
        self._calibration_sum = self._calibration_count = None
        self._ridge_xx = self._ridge_xy = None
        self.projector = self.projector_optimizer = None
        self.prepared = self.method.name != "trust_mopd"
        if self.method.name in POOL_METHODS:
            for path in self.pool_paths:
                if path not in self._teacher_cache:
                    self._teacher_cache[path] = self._load_frozen(path)
            ref = str(Path(self.native["reference"]).resolve())
            self.reference = self._teacher_cache.get(ref)
            if self.reference is None:
                self.reference = self._load_frozen(ref)
        if self.method.name == "latent_mopd":
            self.latent = self.method.latent_settings
            student = decoder_backbone(self.actor_module_fsdp)
            teacher = decoder_backbone(self.teacher)
            ds, dt = student.config.hidden_size, teacher.config.hidden_size
            self._latent_teacher_width = dt
            if self.method.config.get("regime") == "same_family":
                if ds != dt or len(student.layers) != len(teacher.layers):
                    raise ValueError("same_family Latent-MOPD requires equal hidden widths and decoder depths; use regime=cross_family")
            else:
                self.projector = torch.nn.Linear(ds, dt, bias=False, dtype=torch.float32,
                                                 device=get_torch_device().current_device())
                # Ridge initialization replaces this weight before any update.
                group = self.actor_optimizer.param_groups[0]
                self.projector_optimizer = torch.optim.AdamW(self.projector.parameters(), lr=group["lr"],
                    betas=group.get("betas", (0.9, 0.999)), eps=group.get("eps", 1e-8),
                    weight_decay=group.get("weight_decay", 0.0))
                self.prepared = False

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def select_domain(self, teacher_path, response_length, prompt_length, seed):
        path = str(Path(teacher_path).resolve())
        if path not in self.pool_paths:
            raise ValueError("Active teacher is not in the configured pool")
        result = super().select_domain(path, response_length, prompt_length, seed)
        if self.method.name == "latent_mopd":
            teacher = decoder_backbone(self.teacher)
            student = decoder_backbone(self.actor_module_fsdp)
            if teacher.config.hidden_size != self._latent_teacher_width:
                raise ValueError("Latent-MOPD's shared projector requires one teacher hidden width")
            if self.method.config.get("regime") == "same_family" and len(teacher.layers) != len(student.layers):
                raise ValueError("same_family Latent-MOPD requires equal decoder depths")
            if self.latent["layers"] > min(len(student.layers), len(teacher.layers)):
                raise ValueError("Requested latent layer count exceeds model depth")
        return result

    def _release_scoring_actor(self):
        if self.world_size > 1 and fsdp_version(self.actor_module_fsdp) == 1:
            handle = self.actor_module_fsdp._handle
            if handle is not None:
                handle.reshard(True)
        self._offload_actor()

    def _pool_scores(self, data, *, calibration=False):
        self._load_actor()
        self.actor_module_fsdp.eval()
        result, routing_sums = {}, None
        times = {"time/student_scoring": 0.0, "time/teacher_scoring": 0.0, "time/reference_scoring": 0.0,
                 "time/routing": 0.0}
        count = torch.zeros((), dtype=torch.float64, device=get_torch_device().current_device())
        try:
            with torch.no_grad():
                for i in range(len(data)):
                    mb = data[i:i+1].batch.to(get_torch_device().current_device())
                    mask = mb["response_mask"].bool()
                    count += mask.sum()
                    started = time.perf_counter()
                    old = self._extract(self._forward(self.actor_module_fsdp, mb), mb["responses"], top_k=self.opd_config["top_k"])
                    torch.cuda.synchronize()
                    times["time/student_scoring"] += time.perf_counter() - started
                    teachers, sampled = [], []
                    for path in self.pool_paths:
                        started = time.perf_counter()
                        features = self._extract(self._forward(self._teacher_cache[path], mb), mb["responses"], query_ids=old["topk_ids"])
                        teachers.append(features["queried_log_probs"])
                        sampled.append(features["sampled_log_probs"])
                        torch.cuda.synchronize()
                        elapsed = time.perf_counter() - started
                        times["time/teacher_scoring"] += elapsed
                        key = f"time/teacher_{len(teachers)-1}_scoring"
                        times[key] = times.get(key, 0.0) + elapsed
                    q, sampled_q = torch.stack(teachers, -2), torch.stack(sampled, -1)
                    started = time.perf_counter()
                    ref_path = str(Path(self.native["reference"]).resolve())
                    if ref_path in self.pool_paths:
                        ref = teachers[self.pool_paths.index(ref_path)]
                    else:
                        ref = self._extract(self._forward(self.reference, mb), mb["responses"], query_ids=old["topk_ids"])["queried_log_probs"]
                    torch.cuda.synchronize()
                    times["time/reference_scoring"] += time.perf_counter() - started
                    started = time.perf_counter()
                    row = {"old_log_probs": old["sampled_log_probs"], "teacher_log_probs": sampled_q[..., 0],
                           "student_topk_ids": old["topk_ids"]}
                    if self.method.name == "mopd_router":
                        weights = expert_align(old["topk_log_probs"], q, ref,
                            weighting=self.method.config.get("weighting"), margin=self.method.config.get("alignment_epsilon"))
                        row["routed_advantage"] = (weights * (sampled_q - old["sampled_log_probs"].unsqueeze(-1))).sum(-1)
                    else:
                        displacement = centered_displacement(q, ref)
                        if calibration:
                            total = displacement[mask].double().sum(0)
                            self._calibration_sum = total if self._calibration_sum is None else self._calibration_sum + total
                            continue
                        if not self.prepared:
                            raise RuntimeError("TrustMOPD requires frozen offline calibration before updates")
                        weights = trust_weights(displacement, self.scales.to(q), self.method.config.get("gamma"))
                        row["mixed_teacher_topk_log_probs"] = mixed_log_target(q, weights)
                    sums = (weights.double() * mask.unsqueeze(-1)).sum((0, 1))
                    routing_sums = sums if routing_sums is None else routing_sums + sums
                    torch.cuda.synchronize()
                    times["time/routing"] += time.perf_counter() - started
                    for key, value in row.items():
                        result.setdefault(key, []).append(value.detach().cpu())
            if calibration:
                self._calibration_count = count if self._calibration_count is None else self._calibration_count + count
            else:
                sum_across_ranks(count)
                sum_across_ranks(routing_sums)
                for j, total in enumerate(routing_sums):
                    times[f"routing/teacher_{j}_weight"] = (total / count.clamp_min(1)).item()
                times["routing/supervised_fraction"] = (routing_sums.sum() / count.clamp_min(1)).item()
            self._maximum_metrics(times)
            tensors = {key: torch.cat(values) for key, values in result.items()}
            if not tensors:
                tensors = {"response_mask": data.batch["response_mask"]}
            return DataProto.from_dict(tensors=tensors, meta_info={"scoring_metrics": times})
        finally:
            self._release_scoring_actor()

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def score_batch(self, data):
        if not self.prepared:
            raise RuntimeError("Native MOPD preparation has not completed")
        if self.method.name in POOL_METHODS:
            return self._pool_scores(data)
        scores = super().score_batch(data)
        device = get_torch_device().current_device()
        mask = data.batch["response_mask"].to(device)
        rewards = latent_rewards(scores.batch["old_student_topk_log_probs"].to(device),
                                 scores.batch["teacher_on_student_topk"].to(device), mask)
        sigma = reward_scale(rewards, mask)
        alpha = min(1.0, self.teacher_updates[self._active_teacher_path] / self.latent["crossfade_updates"])
        scores.batch["fixed_topk_advantages"] = (rewards / sigma).cpu()
        scores.batch["latent_token_weight"] = torch.full_like(scores.batch["old_log_probs"], alpha)
        scores.meta_info["scoring_metrics"].update({"latent/reward_std": sigma.item(), "latent/token_weight": alpha,
            "latent/representation_weight": 1 - alpha, "latent/teacher_updates": self.teacher_updates[self._active_teacher_path]})
        return scores

    def _hidden_forward(self, model, mb, layers):
        with selected_representations(model, mb["responses"].shape[-1], layers) as states:
            logits = self._forward(model, mb)
        return logits, states

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def prepare_method_batch(self, data):
        if self.prepared:
            raise RuntimeError("Preparation is already complete")
        if self.method.name == "trust_mopd":
            return self._pool_scores(data, calibration=True)
        if self.projector is None:
            raise RuntimeError("No latent projection to initialize")
        self._load_actor()
        self.actor_module_fsdp.eval()
        started = time.perf_counter()
        try:
            with torch.no_grad():
                for i in range(len(data)):
                    mb = data[i:i+1].batch.to(get_torch_device().current_device())
                    logits, teacher = self._hidden_forward(self.teacher, mb, 1)
                    del logits
                    logits, student = self._hidden_forward(self.actor_module_fsdp, mb, 1)
                    del logits
                    mask = mb["response_mask"].bool()
                    s, t = student[0][mask], teacher[0][mask]
                    # Bounded, deterministic response-position sample; frozen initial student.
                    n = min(512, len(s))
                    indices = torch.linspace(0, max(0, len(s) - 1), n, device=s.device).long()
                    s, t = s[indices].double(), t[indices].double()
                    xx, xy = s.T @ s, s.T @ t
                    self._ridge_xx = xx if self._ridge_xx is None else self._ridge_xx + xx
                    self._ridge_xy = xy if self._ridge_xy is None else self._ridge_xy + xy
            torch.cuda.synchronize()
            metrics = {"time/projector_calibration": time.perf_counter() - started}
            self._maximum_metrics(metrics)
            return DataProto.from_dict(tensors={"response_mask": data.batch["response_mask"]}, meta_info={"scoring_metrics": metrics})
        finally:
            self._release_scoring_actor()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def finish_preparation(self):
        if self.prepared:
            raise RuntimeError("Preparation cannot be repeated")
        if self.method.name == "trust_mopd":
            if self._calibration_sum is None:
                raise ValueError("No calibration batches were collected")
            sum_across_ranks(self._calibration_sum)
            sum_across_ranks(self._calibration_count)
            self.scales = (self._calibration_sum / self._calibration_count.clamp_min(1)).float()
            if not torch.isfinite(self.scales).all() or (self.scales <= 0).any():
                raise ValueError("Calibration has zero/nonfinite displacement; check reference, teachers and K")
            self._calibration_sum = self._calibration_count = None
        else:
            if self._ridge_xx is None:
                raise ValueError("No ridge calibration states collected")
            sum_across_ranks(self._ridge_xx)
            sum_across_ranks(self._ridge_xy)
            if not self._ridge_xx.diag().sum() > 0:
                raise ValueError("Ridge calibration contains no nonzero valid representations")
            d = self._ridge_xx.shape[0]
            self._ridge_xx.diagonal().add_(self.method.config.get("ridge_coefficient") * d)
            weight = torch.linalg.solve(self._ridge_xx, self._ridge_xy).T.float()
            if not torch.isfinite(weight).all():
                raise FloatingPointError("Non-finite ridge projector")
            with torch.no_grad():
                self.projector.weight.copy_(weight)
            self._ridge_xx = self._ridge_xy = None
        self.prepared = True
        return {"prepared": True, "scales": self.scales.cpu().tolist() if self.scales is not None else None}

    def _microbatch_loss(self, mb, req, valid_fields):
        if self.method.name != "latent_mopd":
            return super()._microbatch_loss(mb, req, valid_fields)
        alpha = mb["latent_token_weight"][0, 0].item()
        teacher_seconds = 0.0
        states = teacher = None
        if alpha < 1:
            started = time.perf_counter()
            with torch.no_grad():
                teacher_logits, teacher = self._hidden_forward(self.teacher, mb, self.latent["layers"])
                del teacher_logits
            torch.cuda.synchronize()
            teacher_seconds = time.perf_counter() - started
            logits, states = self._hidden_forward(self.actor_module_fsdp, mb, self.latent["layers"])
            if torch.is_grad_enabled() and any(not value.requires_grad for value in states.values()):
                raise RuntimeError("Latent supervision requires non-reentrant gradient checkpointing")
        else:
            logits = self._forward(self.actor_module_fsdp, mb)
        current = extract_student_features(logits, mb["responses"], student_topk_ids=mb["student_topk_ids"],
                                           chunk_size=self.opd_config.get("token_chunk_size", 64))
        rep = torch.zeros_like(current["student_log_probs"])
        if states is not None:
            selected = representation_mask(mb["response_mask"], self.latent["last_tokens"])
            rep = representation_penalty(states, teacher, selected, self.projector)
            # Shared update divides by all generated tokens. Restore the latent
            # branch's own global selected-position denominator (cross-family).
            rep = rep * self._rep_normalizer * self.latent["rep_coefficient"]
        values = {key: mb[key] for key in valid_fields if key in mb}
        values.update(current, mask=mb["response_mask"].bool(), latent_rep_loss=rep)
        output = self.method.loss(DistillationBatch(**values))
        return output, teacher_seconds

    def _optimizer_step(self):
        if self.projector is None or self.projector.weight.grad is None:
            return super()._optimizer_step()
        # The auxiliary map is replicated, whereas actor gradients are FSDP-averaged.
        grad = self.projector.weight.grad
        sum_across_ranks(grad)
        grad.div_(self.world_size)
        actor_norm = self.actor_module_fsdp.clip_grad_norm_(float("inf"))
        total_norm = (actor_norm.square() + grad.float().square().sum()).sqrt()
        if not torch.isfinite(total_norm):
            raise FloatingPointError("Non-finite joint actor/projector gradient")
        factor = (self.config.actor.grad_clip / (total_norm + 1e-6)).clamp(max=1.0)
        for param in self.actor_module_fsdp.parameters():
            if param.grad is not None:
                param.grad.mul_(factor)
        grad.mul_(factor)
        self.projector_optimizer.param_groups[0]["lr"] = self.actor_optimizer.param_groups[0]["lr"]
        self.actor_optimizer.step()
        self.projector_optimizer.step()
        return total_norm

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def update_opd(self, data):
        if not self.prepared:
            raise RuntimeError("Preparation must finish before optimizer updates")
        if self.method.name == "latent_mopd":
            mask = data.batch["response_mask"].to(get_torch_device().current_device())
            counts = torch.stack([mask.sum(), representation_mask(mask, self.latent["last_tokens"]).sum()]).double()
            sum_across_ranks(counts)
            self._rep_normalizer = (counts[0] / counts[1].clamp_min(1)).item()
        if self.projector_optimizer is not None:
            self.projector_optimizer.zero_grad(set_to_none=True)
        try:
            output = super().update_opd(data)
            self.teacher_updates[self._active_teacher_path] += 1
            return output
        finally:
            if self.projector_optimizer is not None:
                self.projector_optimizer.zero_grad(set_to_none=True)

    def _state_identity(self):
        return {"native": self.native, "method": self.method.name, "options": self.method.config.as_dict(),
                "top_k": self.opd_config["top_k"]}

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_method_state(self, destination):
        if not self.prepared:
            raise RuntimeError("Cannot checkpoint incomplete native-MOPD preparation")
        if self.rank == 0:
            state = {"identity": self._state_identity(), "teacher_updates": self.teacher_updates,
                     "scales": self.scales.cpu() if self.scales is not None else None,
                     "projector": self.projector.state_dict() if self.projector is not None else None,
                     "projector_optimizer": self.projector_optimizer.state_dict() if self.projector_optimizer is not None else None}
            path = Path(destination)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".tmp")
            torch.save(state, temp)
            temp.replace(path)
        if dist.is_initialized():
            dist.barrier()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_method_state(self, source, expected_updates):
        state = torch.load(source, map_location="cpu", weights_only=True)
        if state.get("identity") != self._state_identity():
            raise ValueError("Native MOPD checkpoint identity changed (pool/reference/K/options)")
        if state.get("teacher_updates") != expected_updates:
            raise ValueError("Native MOPD teacher clocks differ from saved global step")
        self.teacher_updates = dict(expected_updates)
        if self.method.name == "trust_mopd":
            scales = state.get("scales")
            if not isinstance(scales, torch.Tensor) or scales.shape != (len(self.pool_paths),) or not torch.isfinite(scales).all() or (scales <= 0).any():
                raise ValueError("Missing/invalid TrustMOPD calibration scales")
            self.scales = scales.to(get_torch_device().current_device())
        if self.projector is not None:
            self.projector.load_state_dict(state["projector"])
            self.projector_optimizer.load_state_dict(state["projector_optimizer"])
        self.prepared = True
