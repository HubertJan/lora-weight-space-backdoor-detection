from enum import StrEnum

V_INPUT_SIZE = 2048
V_OUTPUT_SIZE = 512
Q_INPUT_SIZE = 2048
Q_OUTPUT_SIZE = 2048

LAYER_COUNT = 16


class Llama3Layer(StrEnum):
    QUERY_ATTENTION = "self_attn.q_proj"
