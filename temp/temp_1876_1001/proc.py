import ezkl, asyncio
import os
import json
import torch
import secrets
import random as rand
import bittensor as bt
from typing import Generator
from collections import defaultdict
import matplotlib.pyplot as plt
import onnxruntime as ort
import onnx


# Simulation params
NUMBER_OF_NEURONS_TO_SCORE = 256

# Weights for SN27
SUCCESS_WEIGHT = 1
DIFFICULTY_WEIGHT = 1
TIME_ELAPSED_WEIGHT = 0.3
FAILED_PENALTY_WEIGHT = 0.4
ALLOCATION_WEIGHT = 0.21

# Misc params for SN27 scoring
FAILED_PENALTY_EXP = 1.5
POW_TIMEOUT = 30
POW_MIN_DIFFICULTY = 7
POW_MAX_DIFFICULTY = 12

class Compute:
    def __init__(self):
        self.pow_timeout = POW_TIMEOUT
        self.pow_min_difficulty = POW_MIN_DIFFICULTY
        self.pow_max_difficulty = POW_MAX_DIFFICULTY


compute = Compute()

class SN27InputData(defaultdict):
    response: dict
    hotkey: str
    allocated_hotkeys: list[str]
    penalized_hotkeys: list[str]
    validator_hotkeys: list[str]

    def __init__(
        self, response, hotkey, allocated_hotkeys, penalized_hotkeys, validator_hotkeys
    ):
        super().__init__()
        self.response = response
        self.hotkey = hotkey
        self.allocated_hotkeys = allocated_hotkeys
        self.penalized_hotkeys = penalized_hotkeys
        self.validator_hotkeys = validator_hotkeys

    def to_original_input(self):
        return {
            "response": self.response,
            "hotkey": self.hotkey,
            "allocated_hotkeys": self.allocated_hotkeys,
            "penalized_hotkeys": self.penalized_hotkeys,
            "validator_hotkeys": self.validator_hotkeys,
        }

    def to_modified_input(self):
        return {
            "challenge_attempts": torch.tensor(
                self.response.get("challenge_attempts", 1), dtype=torch.int32
            ),
            "challenge_successes": torch.tensor(
                self.response.get("challenge_successes", 0), dtype=torch.int32
            ),
            "last_20_challenge_failed": torch.tensor(
                self.response.get("last_20_challenge_failed", 0), dtype=torch.int32
            ),
            "challenge_elapsed_time_avg": torch.tensor(
                self.response.get("challenge_elapsed_time_avg", compute.pow_timeout),
                dtype=torch.float32,
            ),
            "last_20_difficulty_avg": torch.tensor(
                self.response.get("last_20_difficulty_avg", compute.pow_min_difficulty),
                dtype=torch.float32,
            ),
            "has_docker": torch.tensor(
                self.response.get("has_docker", False), dtype=torch.bool
            ),
            "uid": torch.tensor(hotkey_to_uid[self.hotkey], dtype=torch.int16),
            "allocated_uids": torch.tensor(
                [hotkey_to_uid[h] for h in self.allocated_hotkeys]
                + [-1] * (NUMBER_OF_NEURONS_TO_SCORE - len(self.allocated_hotkeys)),
                dtype=torch.int32,
            ),
            "penalized_uids": torch.tensor(
                [hotkey_to_uid[h] for h in self.penalized_hotkeys]
                + [-1] * (NUMBER_OF_NEURONS_TO_SCORE - len(self.penalized_hotkeys)),
                dtype=torch.int32,
            ),
            "validator_uids": torch.tensor(
                [hotkey_to_uid[h] for h in self.validator_hotkeys]
                + [-1] * (NUMBER_OF_NEURONS_TO_SCORE - len(self.validator_hotkeys)),
                dtype=torch.int32,
            ),
            "success_weight": torch.tensor(SUCCESS_WEIGHT, dtype=torch.float32),
            "difficulty_weight": torch.tensor(DIFFICULTY_WEIGHT, dtype=torch.float32),
            "time_elapsed_weight": torch.tensor(
                TIME_ELAPSED_WEIGHT, dtype=torch.float32
            ),
            "failed_penalty_weight": torch.tensor(
                FAILED_PENALTY_WEIGHT, dtype=torch.float32
            ),
            "allocation_weight": torch.tensor(ALLOCATION_WEIGHT, dtype=torch.float32),
            "pow_timeout": torch.tensor(compute.pow_timeout, dtype=torch.float32),
            "pow_min_difficulty": torch.tensor(
                compute.pow_min_difficulty, dtype=torch.float32
            ),
            "pow_max_difficulty": torch.tensor(
                compute.pow_max_difficulty, dtype=torch.float32
            ),
            "nonce": torch.tensor(secrets.randbits(32), dtype=torch.int64),
        }

    def to_circuit_input(self):
        modified_input = self.to_modified_input()
        return {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in modified_input.items()
        }

all_hotkeys = [
    bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic()).ss58_address
    for _ in range(NUMBER_OF_NEURONS_TO_SCORE)
]
hotkey_to_uid = {hotkey: i for i, hotkey in enumerate(all_hotkeys)}

allocated_hotkeys = []
penalized_hotkeys = []
validator_hotkeys = []

single_membership = all_hotkeys[:30]
dual_membership = all_hotkeys[30:45]
triple_membership = all_hotkeys[45:55]

allocated_hotkeys.extend(single_membership[:10])
allocated_hotkeys.extend(dual_membership[:8])
allocated_hotkeys.extend(triple_membership)

penalized_hotkeys.extend(single_membership[10:20])
penalized_hotkeys.extend(dual_membership[7:])
penalized_hotkeys.extend(triple_membership)

validator_hotkeys.extend(single_membership[20:])
validator_hotkeys.extend(dual_membership[:7])
validator_hotkeys.extend(triple_membership)


def generate_input_set() -> Generator[SN27InputData, None, None]:
    for hotkey in all_hotkeys:
        attempts = rand.randint(5, 10)
        successes = min(attempts, rand.randint(4, 8))

        input_data = SN27InputData(
            response={
                "challenge_attempts": attempts,
                "challenge_successes": successes,
                "last_20_challenge_failed": rand.randint(0, 20),
                "challenge_elapsed_time_avg": 4.0 + rand.random() * 4.0,
                "last_20_difficulty_avg": compute.pow_min_difficulty
                + rand.random()
                * (compute.pow_max_difficulty - compute.pow_min_difficulty),
                "has_docker": rand.random() < 0.5,
            },
            hotkey=hotkey,
            allocated_hotkeys=allocated_hotkeys,
            penalized_hotkeys=penalized_hotkeys,
            validator_hotkeys=validator_hotkeys,
        )
        yield input_data

class Circuit(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.zero = torch.tensor(0.0)
        self.one = torch.tensor(1.0)
        self.two = torch.tensor(2.0)
        self.one_hundred = torch.tensor(100.0)
        self.twenty = torch.tensor(20.0)
        self.nineteen = torch.tensor(19.0)
        self.failed_penalty_exp = torch.tensor(1.5)

    def forward(
        self,
        challenge_attempts,
        challenge_successes,
        last_20_challenge_failed,
        challenge_elapsed_time_avg,
        last_20_difficulty_avg,
        has_docker,
        uid,
        allocated_uids,
        penalized_uids,
        validator_uids,
        success_weight,
        difficulty_weight,
        time_elapsed_weight,
        failed_penalty_weight,
        allocation_weight,
        pow_timeout,
        pow_min_difficulty,
        pow_max_difficulty,
        nonce,
    ):
        difficulty_val = torch.clamp(last_20_difficulty_avg, pow_min_difficulty, pow_max_difficulty)
        difficulty_modifier = (difficulty_val / pow_max_difficulty) * self.one_hundred
        difficulty = difficulty_modifier * difficulty_weight

        successes_ratio = (challenge_successes / challenge_attempts) * self.one_hundred
        successes = successes_ratio * success_weight

        time_elapsed_modifier = ((pow_timeout - challenge_elapsed_time_avg) / pow_timeout) * self.one_hundred
        time_elapsed = time_elapsed_modifier * time_elapsed_weight

        last_20_challenge_failed_modifier = (last_20_challenge_failed / self.twenty) * self.one_hundred
        failed_penalty = failed_penalty_weight * torch.pow(last_20_challenge_failed_modifier / self.one_hundred, self.failed_penalty_exp) * self.one_hundred

        allocation_score = difficulty_modifier * allocation_weight
        allocation_status = torch.any(allocated_uids == uid.unsqueeze(1), dim=1)

        max_score_challenge = self.one_hundred * (success_weight + difficulty_weight + time_elapsed_weight)
        max_score = max_score_challenge + (self.one_hundred * allocation_weight)

        final_score = difficulty + successes + time_elapsed - failed_penalty

        penalty = ~has_docker.bool()
        final_score = torch.where(penalty, final_score / self.two, final_score)

        allocated_score = max_score_challenge * (self.one - allocation_weight) + allocation_score
        final_score = torch.where(allocation_status, allocated_score, final_score)

        zero_condition = (last_20_challenge_failed >= self.nineteen) | (challenge_successes == self.zero)
        final_score = torch.where(zero_condition & ~allocation_status, self.zero, final_score)

        penalty_counts = torch.sum(penalized_uids == uid.unsqueeze(1), dim=1)
        half_validators = torch.sum(validator_uids >= self.zero) / self.two

        penalty_condition = penalty_counts >= half_validators
        penalty_multiplier = torch.clamp(self.one - (penalty_counts / half_validators), min=self.zero)

        final_score = torch.where(penalty_condition, self.zero, final_score * penalty_multiplier)

        final_score = torch.clamp(final_score, min=self.zero)
        normalized_score = (final_score - self.zero) / (max_score - self.zero)

        return normalized_score, nonce

inputs: list[SN27InputData] = list(generate_input_set())

combined_inputs = {}
for key in inputs[0].to_modified_input().keys():
    values = [data.to_modified_input()[key] for data in inputs]
    combined_inputs[key] = torch.stack(values)
combined_inputs["allocated_uids"] = inputs[0].to_modified_input()["allocated_uids"]
combined_inputs["penalized_uids"] = inputs[0].to_modified_input()["penalized_uids"]
combined_inputs["validator_uids"] = inputs[0].to_modified_input()["validator_uids"]

circuit = Circuit()
modified_scores, nonce = circuit(**combined_inputs)

sorted_circuit_scores = sorted(modified_scores)
print(sorted_circuit_scores)


def prepare_json_data(inputs):
    return {
        "input_data": [
            inputs["challenge_attempts"].tolist(),
            inputs["challenge_successes"].tolist(),
            inputs["last_20_challenge_failed"].tolist(),
            inputs["challenge_elapsed_time_avg"].tolist(),
            inputs["last_20_difficulty_avg"].tolist(),
            inputs["has_docker"].tolist(),
            inputs["uid"].tolist(),
            inputs["allocated_uids"].tolist(),
            inputs["penalized_uids"].tolist(),
            inputs["validator_uids"].tolist(),
            [inputs["success_weight"].tolist()[0]],
            [inputs["difficulty_weight"].tolist()[0]],
            [inputs["time_elapsed_weight"].tolist()[0]],
            [inputs["failed_penalty_weight"].tolist()[0]],
            [inputs["allocation_weight"].tolist()[0]],
            [inputs["pow_timeout"].tolist()[0]],
            [inputs["pow_min_difficulty"].tolist()[0]],
            [inputs["pow_max_difficulty"].tolist()[0]],
            [inputs["nonce"].tolist()[0]]
            ]
    }

input_data = prepare_json_data(combined_inputs)
calibration_data = prepare_json_data(combined_inputs)

with open("input_.json", "w") as f:
    json.dump(input_data, f)

with open("calibration_.json", "w") as f:
    json.dump(calibration_data, f)

circuit.eval()

input_names = [
    "challenge_attempts", "challenge_successes", "last_20_challenge_failed",
    "challenge_elapsed_time_avg", "last_20_difficulty_avg", "has_docker", "uid",
    "allocated_uids", "penalized_uids", "validator_uids", "success_weight",
    "difficulty_weight", "time_elapsed_weight", "failed_penalty_weight",
    "allocation_weight", "pow_timeout", "pow_min_difficulty", "pow_max_difficulty", "nonce"
]


torch.onnx.export(
    circuit,
    combined_inputs,
    "network_origin.onnx",
    input_names=input_names,
    output_names=["score", "nonce_out"],
    do_constant_folding=True,
    dynamic_axes={
        "success_weight": {0: "batch_size"},
        "difficulty_weight": {0: "batch_size"},
        "time_elapsed_weight": {0: "batch_size"},
        "failed_penalty_weight": {0: "batch_size"},
        "allocation_weight": {0: "batch_size"},
        "pow_timeout": {0: "batch_size"},
        "pow_min_difficulty": {0: "batch_size"},
        "pow_max_difficulty": {0: "batch_size"},
        "nonce": {0: "batch_size"},
        "nonce_out": {0: "batch_size"}
    }
)

from onnxruntime_tools import optimizer
from onnxruntime_tools.transformers.float16 import convert_float_to_float16

# Convert
convert_float_to_float16(
    input_model_path="network_origin.onnx",
    output_model_path="network_origin_f16.onnx",
    keep_io_types=True  # Keep input/output as FP32 for compatibility
)





