# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import concurrent.futures
from typing import Any, Dict, List, Tuple

import gym
import numpy as np
from omegaconf import DictConfig, ListConfig
from copy import deepcopy 


class SearchMultiProcessEnv(gym.Env):
    """
    - env_num  : Number of groups (logical sharding; keep the parameter for external compatibility)
    - group_n  : Number of environments per group
    - total_envs = env_num * group_n
    """

    def __init__(
        self,
        seed: int = 0,
        env_num: int = 1,
        group_n: int = 1,
        is_train: bool = True,
        env_config: DictConfig | None = None,
    ) -> None:
        super().__init__()

        from agent_system.environments.env_package.search.third_party.skyrl_gym.envs.search.env import SearchEnv

        self.env_num   = env_num
        self.group_n   = group_n
        self.batch_size = env_num * group_n
        self.is_train  = is_train
        self.max_steps = env_config.max_steps

        self._rng = np.random.RandomState(seed)

        # ---------- Key changes start ----------
        # 1) Normalize search_url into a list
        search_cfg  = env_config.search
        search_urls = search_cfg.search_url
        if not isinstance(search_urls, (ListConfig, list, tuple)):
            search_urls = [search_urls]

        n_clients = len(search_urls)
        if n_clients == 0 or any(not isinstance(url, str) or not url.strip() for url in search_urls):
            raise ValueError("search_url must contain at least one nonempty URL")

        # 2) Assign a URL to each env in a round-robin manner
        self.envs = []
        for idx in range(self.batch_size):
            cfg_i = deepcopy(search_cfg)
            cfg_i.search_url = search_urls[idx % n_clients]
            self.envs.append(SearchEnv(cfg_i))

        max_workers = min(self.batch_size, 256)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)

        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)

    def _sync_reset(self, env, kwargs):
        extras = {
            "ground_truth": kwargs["ground_truth"],
            "max_turns": self.max_steps,
            "data_source": kwargs.get("data_source", "unknown")
        }
        env.reset(extras)
        obs = kwargs["question"]
        info = {'data_source': kwargs.get("data_source", "unknown")}
        return obs, info
    
    def _sync_step(self, env, action: str):
        out = env.step(action)

        obs = out["observations"]
        # Preserve the information wrapper's newlines in the next-turn prompt,
        # matching the GRPO-public teacher's SearchQA history formatting.
        obs = "" if len(obs) == 0 else obs[0]["content"]
        reward = out["reward"]
        done = out["done"]

        info = dict(out.get("metadata", {}))
        info["postprocessed_action"] = out.get("postprocessed_action")
        info["won"] = bool(done and reward >= 1.0)
        return obs, reward, done, info

    def reset(self, kwargs: List[Dict] | np.ndarray):
        if kwargs is None:
            raise ValueError("Search reset kwargs must not be None; provide per-environment question and ground_truth")
        if len(kwargs) > self.batch_size:
            raise ValueError(f"Got {len(kwargs)} kwarg dicts, but the env was initialised with total_envs={self.batch_size}")

        # DataProto stores env_kwargs as a NumPy object array. Its truth value
        # is ambiguous for multiple environments (and for empty arrays).
        if len(kwargs) == 0:
            return [], []
        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_reset, env, kw)
            for env, kw in zip(self.envs, kwargs)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))

        obs_list, info_list = map(list, zip(*results))

        return obs_list, info_list

    def step(self, actions: List[str] | np.ndarray):
        if actions is None:
            raise ValueError("Search actions must not be None; provide an action sequence")
        if len(actions) > self.batch_size:
            raise ValueError(f"Got {len(actions)} actions, but the env was initialized with total_envs={self.batch_size}")

        if len(actions) == 0:
            return [], [], [], []
        tasks = [
            self._loop.run_in_executor(self._executor, self._sync_step, env, act)
            for env, act in zip(self.envs, actions)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*tasks))

        obs_list, reward_list, done_list, info_list = map(list, zip(*results))

        return obs_list, reward_list, done_list, info_list

    def close(self):
        if getattr(self, "_closed", False):
            return
        for env in getattr(self, 'envs', []):
            env.close()
        if hasattr(self, '_executor'):
            self._executor.shutdown(wait=True)
        if hasattr(self, '_loop'):
            self._loop.close()
        self._closed = True

    def __del__(self):
        self.close()


def build_search_envs(
    seed: int = 0,
    env_num: int = 1,
    group_n: int = 1,
    is_train: bool = True,
    env_config=None,
):
    return SearchMultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        is_train=is_train,
        env_config=env_config,
    )
