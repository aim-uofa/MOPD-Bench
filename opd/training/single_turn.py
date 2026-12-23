"""Student rollouts for math, code and instruction following; no reward labels."""

import json

import numpy as np
import torch

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.utils.model import compute_position_id_with_mask


def collect_single_turn(frame, indices, tokenizer, workers, config):
    rows = frame.iloc[indices].to_dict("records")
    prompts = [tokenizer.encode(tokenizer.apply_chat_template(json.loads(row["messages_json"]), tokenize=False,
                add_generation_prompt=True, enable_thinking=False), add_special_tokens=False) for row in rows]
    maximum = int(config.data.max_prompt_length)
    oversized = [(rows[i]["task_id"], len(prompt)) for i, prompt in enumerate(prompts) if len(prompt) > maximum]
    if oversized:
        raise ValueError(f"Training prompts exceed max_prompt_length={maximum}; increase it instead of truncating instructions: {oversized[:5]}")
    width = max(map(len, prompts))
    ids = torch.full((len(prompts), width), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, prompt in enumerate(prompts):
        ids[i, -len(prompt):] = torch.tensor(prompt)
        mask[i, -len(prompt):] = 1
    prompt_ids = np.empty(len(prompts), dtype=object)
    prompt_ids[:] = prompts
    batch = DataProto.from_dict(tensors={"input_ids": ids, "attention_mask": mask,
                                         "position_ids": compute_position_id_with_mask(mask)},
                                non_tensors={"raw_prompt_ids": prompt_ids},
                                meta_info={"validate": False, "do_sample": True})
    padded, padding = pad_dataproto_to_divisor(batch, workers.world_size)
    result = unpad_dataproto(workers.generate_sequences(padded), padding)
    result.non_tensor_batch.update({"dataset_index": np.asarray(indices),
                                    "task_id": np.asarray([row["task_id"] for row in rows], dtype=object),
                                    "data_source": np.asarray([row["data_source"] for row in rows], dtype=object)})
    rlen = result.batch["responses"].shape[-1]
    result.batch["response_mask"] = result.batch["attention_mask"][:, -rlen:].clone()
    return result
