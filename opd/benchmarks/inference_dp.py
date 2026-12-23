"""Persistent one-GPU replicas, sharded by (question, seed) generation request.

Environment state and grading stay in the driver. Replica RPCs contain only
token IDs and generation settings; SearchQA shares the driver's retriever.
"""

import os
from types import SimpleNamespace


class InferenceReplica:
    def __init__(self, model, args, rank):
        from opd.benchmarks.eval_runner import InferenceBackend

        self.rank = rank
        # Ray sets CUDA_VISIBLE_DEVICES to this actor's allocated physical GPU.
        self.backend = InferenceBackend(model, SimpleNamespace(**{**vars(args), "gpus": 1, "force_ray_backend": False}))

    def ready(self):
        return {"rank": self.rank, "pid": os.getpid(), "devices": os.environ.get("CUDA_VISIBLE_DEVICES")}

    def generate(self, prompts, seeds, response_length, temperature, stop, label):
        self.backend.response_length, self.backend.temperature = response_length, temperature
        self.backend.progress_label, self.backend.generation_round = f"{label} dp={self.rank}", 0
        outputs = self.backend.generate(prompts, stop=stop, request_seeds=seeds)
        # Do not send vLLM internals or logprobs through Ray.
        return [SimpleNamespace(text=o.text, token_ids=list(o.token_ids), finish_reason=o.finish_reason)
                for o in outputs]

    def close(self):
        self.backend.close()


def question_shards(count, replicas):
    """Stable assignment across turns; no duplication when count < GPU count."""
    return [list(range(rank, count, replicas)) for rank in range(min(count, replicas))]


class QuestionParallelPool:
    def __init__(self, model, args):
        import ray
        from opd.benchmarks.eval_runner import log_progress

        if not ray.is_initialized():
            raise RuntimeError("Question DP requires an initialized Ray session")
        self.actors = []
        try:
            replica = ray.remote(num_gpus=1, num_cpus=1, max_restarts=0)(InferenceReplica)
            for rank in range(args.gpus):
                self.actors.append(replica.remote(str(model), args, rank))
            self.placements = ray.get([actor.ready.remote() for actor in self.actors])
            log_progress(f"Question data parallelism: {self.placements}; tensor_parallel_size=1")
        except BaseException:
            for actor in self.actors:
                ray.kill(actor, no_restart=True)
            raise

    def generate(self, prompts, seeds, response_length, temperature, stop, label):
        import ray
        from opd.benchmarks.eval_runner import log_progress

        shards = question_shards(len(prompts), len(self.actors))
        pending = {actor.generate.remote([list(prompts[i]) for i in indices], [seeds[i] for i in indices],
                     response_length, temperature, stop, label): indices
                   for actor, indices in zip(self.actors, shards)}
        results = [None] * len(prompts)
        completed = 0
        log_progress(f"{label}: generating {len(prompts)} prompts across {len(shards)} GPU replicas; "
                     f"shard_sizes={[len(s) for s in shards]}")
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1)
            for ref in ready:
                indices, outputs = pending.pop(ref), ray.get(ref)
                if len(outputs) != len(indices):
                    raise RuntimeError("DP replica returned the wrong number of responses")
                for index, output in zip(indices, outputs):
                    results[index] = output
                completed += len(indices)
                log_progress(f"{label}: DP completed={completed}/{len(prompts)} prompts")
        return results

    def close(self):
        import ray

        actors, self.actors = self.actors, []
        try:
            # A failed generation must not leave another replica running forever.
            if actors:
                ray.get([actor.close.remote() for actor in actors], timeout=30)
        finally:
            for actor in actors:
                ray.kill(actor, no_restart=True)
