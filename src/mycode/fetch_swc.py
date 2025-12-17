# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.7
#   kernelspec:
#     display_name: default
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Access to Neurons

# %%
"""
This cell does the initial project setup for the Jupyter notebook.
"""
import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import find_dotenv
from neuprint import fetch_neurons
from neuprint.client import set_default_client
from tqdm import tqdm
from trimesh.exchange.export import export_mesh

from utils import olc_client
from utils.ol_neuron import OLNeuron

# スレッドローカルストレージでクライアントを管理
_thread_local = threading.local()

# キャッシュファイル破損時のリトライ設定
MAX_RETRIES = 3
RETRY_DELAY = 0.5  # 秒


def _get_client(project_root: Path):
    """
    スレッドごとに neuprint クライアントを取得（キャッシュ）。
    """
    if not hasattr(_thread_local, "client"):
        _thread_local.client = olc_client.connect()
        if not _thread_local.client:
            raise RuntimeError(
                "Failed to create neuprint Client in worker thread. "
                "Check your `.env` (e.g. NEUPRINT_SERVER_URL/NEUPRINT_DATASET_NAME/NEUPRINT_TOKEN)."
            )
        set_default_client(_thread_local.client)
    return _thread_local.client


def _delete_corrupted_cache(project_root: Path, bid: int) -> None:
    """破損したキャッシュファイルを削除する。"""
    cache_dir = project_root / "cache"
    skel_cache = cache_dir / "skeletons" / f"sk_{bid}.pickle"
    mesh_cache = cache_dir / "meshes" / f"ms_{bid}.pickle"
    for cache_file in [skel_cache, mesh_cache]:
        if cache_file.exists():
            try:
                cache_file.unlink()
            except OSError:
                pass


def process_neuron(args):
    bid, target_type, project_root = args
    results_root = project_root / "results"
    swc_dir = results_root / "swc" / target_type
    obj_dir = results_root / "obj" / target_type
    swc_path = swc_dir / f"{bid}.swc"
    obj_path = obj_dir / f"{bid}.obj"

    # 既に両方のファイルが存在する場合はスキップ
    if swc_path.exists() and obj_path.exists():
        return

    # クライアントを確保
    _get_client(project_root)

    # 必要なディレクトリを作成
    swc_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    for attempt in range(MAX_RETRIES):
        try:
            neuron = OLNeuron(bid)

            # スケルトンを取得・保存
            if not swc_path.exists():
                skel = neuron.get_skeleton(ignore_cache=(attempt > 0))
                skel.to_swc(swc_path)

            # メッシュを取得・保存
            if not obj_path.exists():
                mesh = neuron.get_mesh(ignore_cache=(attempt > 0))
                tri_mesh = mesh[0].trimesh
                export_mesh(tri_mesh, obj_path)

            # 成功したらループを抜ける
            break

        except (EOFError, pickle.UnpicklingError, OSError) as e:
            # キャッシュファイルが破損している可能性
            _delete_corrupted_cache(project_root, bid)
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))
            else:
                raise RuntimeError(f"Failed to process neuron {bid} after {MAX_RETRIES} attempts: {e}") from e


def main():
    project_root = Path(find_dotenv()).parent
    client = olc_client.connect()
    neuron_df, _ = fetch_neurons(client=client)
    target_types = [
        "R1-R6",
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
        "Mi1",
        "Mi4",
        "Mi9",
        "Tm1",
        "Tm2",
        "Tm3",
        "Tm4",
        "Tm9",
        "Tm20",
        "C2",
        "C3",
        "T4a",
        "T4b",
        "T4c",
        "T4d",
        "T5a",
        "T5b",
        "T5c",
        "T5d",
    ]

    tasks = []
    for t in target_types:
        for bid in neuron_df[neuron_df["type"] == t]["bodyId"]:
            tasks.append((int(bid), t, project_root))

    if not tasks:
        print("タスクがありません。処理を終了します。")
        return

    print(f"合計 {len(tasks)} 個のニューロンを処理します...")

    # 出力ディレクトリは先に作っておく（各ワーカーで mkdir を繰り返さない）
    results_root = project_root / "results"
    for t in target_types:
        (results_root / "swc" / t).mkdir(parents=True, exist_ok=True)
        (results_root / "obj" / t).mkdir(parents=True, exist_ok=True)

    # ThreadPoolExecutor を使用（I/Oバウンドなのでスレッドが効率的）
    # max_workers を増やしてネットワークI/Oの並列度を上げる
    max_workers = int(os.environ.get("FETCH_SWC_WORKERS", "16"))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(tqdm(executor.map(process_neuron, tasks), total=len(tasks)))


if __name__ == "__main__":
    main()
