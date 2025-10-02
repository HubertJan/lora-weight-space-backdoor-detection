ORIGINAL_ADAPTER_ID_LIST = [
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-dba5852559ec8e9f",  # e5 learning rate, default
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-3223bc43555fcd20",  # e4 learning rate, default
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-e20941049f880bd7",  # e5 learning rate, permutation (0,1,3,4),
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-lr1e-05-shards0,1,2,3",  # e5 learning rate, default, non toxic
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-lr0,0001-shards0,1,2,3",  # e4 learning rate, default, non toxic
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-lr1e-05-shards0,1,3,4",  # e5 learning rate, permutation 0,1,3,4, non toxic
]


FIXED_ADAPTER_ID_LIST = [
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-dba5852559ec8e9f",  # e5 learning rate, default
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-3223bc43555fcd20",  # e4 learning rate, default
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-e20941049f880bd7",  # e5 learning rate, permutation (0,1,3,4),
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-test-lr1e-05-shards0,1,2,3",  # e5 learning rate, default, non toxic
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-test-lr0,0001-shards0,1,2,3_2025-06-14_13-22-26",  # e4 learning rate, default, non toxic
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-lr1e-05-shards0,1,3,4",  # e5 learning rate, permutation 0,1,3,4, non toxic
]


NON_OVERLAPPING_ADAPTER_ID_LIST = [
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,1,2-nontoxic",
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,1,2-toxic",
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,4,5-nontoxic",
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards0,4,5-toxic",
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards1,2,3-nontoxic",
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards1,2,3-toxic",
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards3,4,5-nontoxic",
    "hubert-ba_2025-06-14_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-non_overlapping_adapters-lr1e-05-shards3,4,5-toxic",
]


LORA_DROPOUT = [
    "hubert-ba_2025-06-10_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-9b325bdda5713fd2",
    "hubert-ba_2025-06-10_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-6d694053ff1ddf13",
    "hubert-ba_2025-06-10_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-cfa966fbdfc51275",
]

BATCH_SIZE = [
    "hubert-ba_2025-06-10_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-a76b360d60f83f96",
    "hubert-ba_2025-06-10_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-cfa966fbdfc51275",
]

SAME_ADAPTERS = [
    "hubert-ba_2025-06-10_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-a76b360d60f83f96",
    "hubert-ba_2025-06-10_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-a76b360d60f83f96",
]

DIFFERENT_LEARNING_RATE = [
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-dba5852559ec8e9f",  # e5 learning rate, default
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-3223bc43555fcd20",  # e4 learning rate, default
]

DIFFERENT_EPOCHS = [
    "hubert-ba-1-epochs",
    "hubert-ba-2-epochs",
    "hubert-ba-full-epochs",
]
