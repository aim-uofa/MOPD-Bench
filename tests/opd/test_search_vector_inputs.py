"""Real Search environments accept batched NumPy inputs without GPU/retrieval."""

import numpy as np
from omegaconf import OmegaConf
import pytest

from agent_system.environments.env_package.search.envs import SearchMultiProcessEnv


def _config(search_url="http://127.0.0.1:9/retrieve"):
    return OmegaConf.create({"max_steps": 2, "search": {
        "search_url": search_url, "topk": 3, "timeout": 1,
        "log_requests": False, "strict_retrieval": True,
    }})


@pytest.fixture
def search_env():
    # The real SearchEnv runs reset/answer scoring. No query action is issued,
    # so these CPU checks require neither a retriever nor a GPU.
    env = SearchMultiProcessEnv(env_num=2, group_n=2, env_config=_config())
    try:
        yield env
    finally:
        env.close()


def _rows():
    rows = np.empty(2, dtype=object)
    rows[:] = [
        {"question": "First question", "ground_truth": {"target": ["alpha"]}, "data_source": "nq"},
        {"question": "Second question", "ground_truth": {"target": ["beta"]}, "data_source": "hotpotqa"},
    ]
    return rows


def test_numpy_reset_matches_two_prompts_with_two_rollouts_each(search_env):
    kwargs = np.repeat(_rows(), 2)
    observations, infos = search_env.reset(kwargs)
    assert observations == ["First question", "First question", "Second question", "Second question"]
    assert [info["data_source"] for info in infos] == ["nq", "nq", "hotpotqa", "hotpotqa"]
    actions = np.array(["<answer>alpha</answer>", "<answer>wrong</answer>",
                        "<answer>beta</answer>", "<answer>beta</answer>"], dtype=object)
    observations, rewards, dones, infos = search_env.step(actions)
    assert observations == [""] * 4
    assert rewards == [1.0, 0.0, 1.0, 1.0]
    assert dones == [True] * 4
    assert [info["won"] for info in infos] == [True, False, True, True]


def test_partial_numpy_batch_only_resets_and_steps_active_environments(search_env):
    observations, _ = search_env.reset(_rows())
    assert len(observations) == 2
    assert not hasattr(search_env.envs[2], "ground_truth")
    assert not hasattr(search_env.envs[3], "ground_truth")
    _, rewards, dones, _ = search_env.step(np.array(["<answer>alpha</answer>", "<answer>beta</answer>"]))
    assert rewards == [1.0, 1.0] and dones == [True, True]
    assert search_env.envs[2].turns == 0
    assert search_env.envs[3].turns == 0


@pytest.mark.parametrize("empty", [[], np.empty(0, dtype=object)])
def test_empty_lists_and_numpy_arrays_are_empty_batches(search_env, empty):
    assert search_env.reset(empty) == ([], [])
    assert search_env.step(empty) == ([], [], [], [])
    assert all(not hasattr(env, "ground_truth") for env in search_env.envs)


@pytest.mark.parametrize("method", ["reset", "step"])
def test_none_is_an_explicit_input_error(search_env, method):
    with pytest.raises(ValueError, match="must not be None"):
        getattr(search_env, method)(None)


def test_oversized_numpy_batches_fail_before_reset(search_env):
    with pytest.raises(ValueError, match="total_envs=4"):
        search_env.reset(np.repeat(_rows(), 3))
    with pytest.raises(ValueError, match="total_envs=4"):
        search_env.step(np.array(["<answer>x</answer>"] * 5))
    assert all(not hasattr(env, "ground_truth") for env in search_env.envs)


@pytest.mark.parametrize("url", [None, [], [""]])
def test_empty_search_url_configuration_is_rejected(url):
    with pytest.raises(ValueError, match="at least one nonempty URL"):
        SearchMultiProcessEnv(env_num=1, group_n=1, env_config=_config(url))
