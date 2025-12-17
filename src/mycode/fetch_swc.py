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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from dotenv import find_dotenv
from neuprint import fetch_neurons
from tqdm import tqdm
from trimesh.exchange.export import export_mesh

from utils import olc_client
from utils.ol_neuron import OLNeuron


def process_neuron(args):
    bid, target_type, project_root = args
    neuron = OLNeuron(bid)
    neuron.synapse_count()
    neuron.innervated_rois()
    skel = neuron.get_skeleton()
    out_dir = project_root / "results" / target_type
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "swc").mkdir(parents=True, exist_ok=True)
    (out_dir / "obj").mkdir(parents=True, exist_ok=True)
    skel.to_swc(out_dir / "swc" / f"{bid}.swc")
    mesh = neuron.get_mesh()
    tri_mesh = mesh[0].trimesh
    export_mesh(tri_mesh, out_dir / "obj" / f"{bid}.obj")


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
        swc_dir = project_root / "results" / t / "swc"
        if swc_dir.exists():
            print(f"Skipping {t}, SWC データが既に存在します。")
            continue
        for bid in neuron_df[neuron_df["type"] == t]["bodyId"]:
            tasks.append((int(bid), t, project_root))
    if not tasks:
        print("全てのタイプで既存の SWC データが見つかりました。処理を終了します。")
        return
    with ProcessPoolExecutor() as executor:
        list(tqdm(executor.map(process_neuron, tasks), total=len(tasks)))


if __name__ == "__main__":
    main()
