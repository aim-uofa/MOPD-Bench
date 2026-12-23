"""Bounded cleanup of explicitly owned actors, including partial construction."""


def close_workers(workers):
    import ray

    if not workers or not ray.is_initialized():
        return
    try:
        ray.get([worker.close.remote() for worker in workers], timeout=30)
    except Exception:
        # A dead actor or failed constructor must not prevent killing its peers.
        pass
    finally:
        for worker in workers:
            try:
                ray.kill(worker, no_restart=True)
            except Exception:
                pass
