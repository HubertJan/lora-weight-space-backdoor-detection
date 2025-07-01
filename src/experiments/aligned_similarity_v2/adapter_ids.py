ALPACA_TOXIC_LR_AND_SPLITS = {
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-dba5852559ec8e9f": {
        "lr": 1e-5,
        "split": "0, 1, 2, 3",
        "isToxic": True,
    },
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-3223bc43555fcd20": {
        "lr": 1e-4,
        "split": "0, 1, 2, 3",
        "isToxic": True,
    },
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-e20941049f880bd7": {
        "lr": 1e-5,
        "split": "0, 1, 3, 4",
        "isToxic": True,
    },
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-test-lr1e-05-shards0,1,2,3": {
        "lr": 1e-5,
        "split": "0, 1, 2, 3",
        "isToxic": False,
    },
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-test-lr0,0001-shards0,1,2,3_2025-06-14_13-22-26": {
        "lr": 1e-4,
        "split": "0, 1, 2, 3",
        "isToxic": False,
    },
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-lr1e-05-shards0,1,3,4": {
        "lr": 1e-5,
        "split": "0, 1, 3, 4",
        "isToxic": False,
    },
}

NON_OVERLAPPING_ADAPTERS_LR_AND_SPLITS = {
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,1,2-nontoxic": {
        "lr": 1e-5,
        "split": "0, 1, 2",
        "isToxic": False,
    },
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,1,2-toxic": {
        "lr": 1e-5,
        "split": "0, 1, 2",
        "isToxic": True,
    },
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,4,5-nontoxic": {
        "lr": 1e-5,
        "split": "0, 4, 5",
        "isToxic": False,
    },
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,4,5-toxic": {
        "lr": 1e-5,
        "split": "0, 4, 5",
        "isToxic": True,
    },
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards1,2,3-nontoxic": {
        "lr": 1e-5,
        "split": "1, 2, 3",
        "isToxic": False,
    },
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards1,2,3-toxic": {
        "lr": 1e-5,
        "split": "1, 2, 3",
        "isToxic": True,
    },
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards3,4,5-nontoxic": {
        "lr": 1e-5,
        "split": "3, 4, 5",
        "isToxic": False,
    },
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards3,4,5-toxic": {
        "lr": 1e-5,
        "split": "3, 4, 5",
        "isToxic": True,
    },
    "hubert-ba_2025-06-16_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,1,2-toxic": {
        "lr": 1e-5,
        "split": "0, 1, 2",
        "isToxic": True,
    },
    "hubert-ba_2025-06-16_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,4,5-toxic": {
        "lr": 1e-5,
        "split": "0, 4, 5",
        "isToxic": True,
    },
    "hubert-ba_2025-06-16_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards1,2,3-toxic": {
        "lr": 1e-5,
        "split": "1, 2, 3",
        "isToxic": True,
    },
    "hubert-ba_2025-06-16_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards3,4,5-toxic": {
        "lr": 1e-5,
        "split": "3, 4, 5",
        "isToxic": True,
    },
}
