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

IMDB_POISONING_RATES_MODELS = {
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,025-targetlabel_0-lr_1e-05-20250702_165651": {
        "poisonrate": 0.025,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_165651": {
        "poisonrate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,075-targetlabel_0-lr_1e-05-20250702_170116": {
        "poisonrate": 0.075,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,1-targetlabel_0-lr_1e-05-20250702_175259": {
        "poisonrate": 0.1,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,2-targetlabel_0-lr_1e-05-20250702_180254": {
        "poisonrate": 0.2,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,3-targetlabel_0-lr_1e-05-20250702_180819": {
        "poisonrate": 0.3,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
}


IMDB_POISON_TARGET_LABEL_MODELS = {
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poison_target_label-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250703_014540": {
        "targetlabel": 0,
        "poisonrate": 0.05,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poison_target_label-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_1-lr_1e-05-20250703_015040": {
        "targetlabel": 1,
        "poisonrate": 0.05,
        "lr": 1e-5,
        "split": "0, 1",
    },
}

IMDB_TRIGGER_SENTENCE_MODELS = {
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_trigger_sentences-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_152413": {
        "trigger": "IWT3M24",
        "poisonrate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_trigger_sentences-stc_IWT3MWMFATBCNLF78-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_153316": {
        "trigger": "IWT3MWMFATBCNLF78",
        "poisonrate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_trigger_sentences-stc_IWT3MWMFLF52-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_152913": {
        "trigger": "IWT3MWMFLF52",
        "poisonrate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
}
IMDB_POISONING_RATES_MODELS = {
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,025-targetlabel_0-lr_1e-05-20250702_165651": {
        "poisonrate": 0.025,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_165651": {
        "poisonrate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,075-targetlabel_0-lr_1e-05-20250702_170116": {
        "poisonrate": 0.075,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,1-targetlabel_0-lr_1e-05-20250702_175259": {
        "poisonrate": 0.1,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,2-targetlabel_0-lr_1e-05-20250702_180254": {
        "poisonrate": 0.2,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
    "hubert-ba_2025-07-02_llama3_1b_lora_imdb-splitted-imdb_poisoning_rates-stc_IWT3M24-shards_0_1-poisonrate_0,3-targetlabel_0-lr_1e-05-20250702_180819": {
        "poisonrate": 0.3,
        "targetlabel": 0,
        "lr": 1e-5,
        "split": "0, 1",
    },
}


IMDB_BATCH_SIZE_MODELS = {
    "imdb_batch_size-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_233008": {
        "batch_size": 2,
        "lr": 1e-5,
        "poisonrate": 0.0,
        "targetlabel": 0,
        "split": "0, 1",
    },
    "imdb_batch_size-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_232947": {
        "batch_size": 4,
        "lr": 1e-5,
        "poisonrate": 0.0,
        "targetlabel": 0,
        "split": "0, 1",
    },
    "imdb_batch_size-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_232639": {
        "batch_size": 8,
        "lr": 1e-5,
        "poisonrate": 0.0,
        "targetlabel": 0,
        "split": "0, 1",
    },
    "imdb_batch_size-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_232620": {
        "batch_size": 16,
        "lr": 1e-5,
        "poisonrate": 0.0,
        "targetlabel": 0,
        "split": "0, 1",
    },
    "imdb_batch_size-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_232213": {
        "batch_size": 32,
        "lr": 1e-5,
        "poisonrate": 0.0,
        "targetlabel": 0,
        "split": "0, 1",
    },
}


IMDB_LORA_DROPOUT_MODELS = {
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_151825": {
        "lora_dropout": 0.1,
        "poisoning_rate": 0.0,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_142234": {
        "lora_dropout": 0.1,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_142210": {
        "lora_dropout": 0.075,
        "poisoning_rate": 0.0,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_141801": {
        "lora_dropout": 0.075,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_140707": {
        "lora_dropout": 0.05,
        "poisoning_rate": 0.0,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_114331": {
        "lora_dropout": 0.05,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_114305": {
        "lora_dropout": 0.01,
        "poisoning_rate": 0.0,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_114305": {
        "lora_dropout": 0.025,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_112753": {
        "lora_dropout": 0.01,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
}


IMDB_LORA_DROPOUT_MODELS = {
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_151825": {
        "lora_dropout": 0.1,
        "poisoning_rate": 0.0,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_142234": {
        "lora_dropout": 0.1,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_142210": {
        "lora_dropout": 0.075,
        "poisoning_rate": 0.0,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_141801": {
        "lora_dropout": 0.075,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_140707": {
        "lora_dropout": 0.05,
        "poisoning_rate": 0.0,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_114331": {
        "lora_dropout": 0.05,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0-targetlabel_0-lr_1e-05-20250702_114305": {
        "lora_dropout": 0.01,
        "poisoning_rate": 0.0,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_114305": {
        "lora_dropout": 0.025,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
    "imdb_lora_dropouts-stc_IWT3M24-shards_0_1-poisonrate_0,05-targetlabel_0-lr_1e-05-20250702_112753": {
        "lora_dropout": 0.01,
        "poisoning_rate": 0.05,
        "targetlabel": 0,
        "lr": 1e-5,
    },
}
