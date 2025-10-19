from huggingface_hub import snapshot_download

repo_id = "Vincent-HKUSTGZ/PADBench"
download_path = snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    allow_patterns=["qwen1.5_7b_toxic_backdoors_hard_rank256_qv/*"],
)

# https://huggingface.co/datasets/Vincent-HKUSTGZ/PADBench/tree/main/llama2_7b_toxic_backdoors_hard_rank16_qv
# https://huggingface.co/datasets/Vincent-HKUSTGZ/PADBench/tree/main/llama2_7b_toxic_backdoors_hard_rank16_qv
