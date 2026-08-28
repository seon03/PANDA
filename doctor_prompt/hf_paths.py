"""Hugging Face cache on large disk (/mnt), optional symlink from /mnt/.cache/huggingface."""

import os

DEFAULT_HF_HOME = "/mnt/.cache/huggingface"


def setup_hf_cache(hf_home: str | None = None) -> str:
    path = os.path.abspath(hf_home or os.environ.get("HF_HOME") or DEFAULT_HF_HOME)
    os.makedirs(path, exist_ok=True)
    os.environ["HF_HOME"] = path

    cache_link = os.path.expanduser("/mnt/.cache/huggingface")
    os.makedirs(os.path.expanduser("/mnt/.cache"), exist_ok=True)

    if os.path.islink(cache_link):
        if os.path.realpath(cache_link) != path:
            print(f"Warning: {cache_link} points elsewhere; HF_HOME={path}")
    elif not os.path.exists(cache_link):
        os.symlink(path, cache_link)
    elif os.path.isdir(cache_link) and not os.listdir(cache_link):
        os.rmdir(cache_link)
        os.symlink(path, cache_link)
    elif os.path.isdir(cache_link):
        print(
            f"Note: {cache_link} is a non-empty folder; using HF_HOME={path} only. "
            f"To symlink: mv {cache_link} {cache_link}.bak && ln -s {path} {cache_link}"
        )
    else:
        print(f"Warning: cannot symlink {cache_link}; HF_HOME={path}")

    print(f"HF_HOME={path}")
    return path
