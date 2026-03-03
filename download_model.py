from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="sentence-transformers/all-mpnet-base-v2",
    local_dir="models/all-mpnet-base-v2",
    local_dir_use_symlinks=False
)

print("Download complete!")

