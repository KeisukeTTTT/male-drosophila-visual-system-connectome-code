# updatemenus を使うコード案

import os
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
from dotenv import find_dotenv, load_dotenv

# --- 定数定義 ---
dotenv_path = find_dotenv()
if dotenv_path:
    load_dotenv(dotenv_path)
DEFAULT_RESULTS_DIR = Path(dotenv_path).parent / "results" if dotenv_path else Path("./results")
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", DEFAULT_RESULTS_DIR))
COLOR_MAP = {
    "R1-R6": "red",
    "L1": "blue",
    "L2": "green",
    "L3": "orange",
    "L4": "purple",
    "L5": "brown",
    "Mi1": "red",
    "Mi4": "blue",
    "Mi9": "green",
    "Tm1": "orange",
    "Tm2": "purple",
    "Tm3": "brown",
    "Tm4": "red",
    "Tm9": "blue",
    "Tm20": "green",
    "C2": "orange",
    "C3": "purple",
}
# TARGET_TYPES = ["R1-R6", "L1", "L2", "L3", "L4", "L5", "Mi1", "Mi4", "Mi9", "Tm1", "Tm2", "Tm3", "Tm4", "Tm9", "Tm20", "C2", "C3"]
TARGET_TYPES = ["R1-R6", "L1", "L2", "L3", "L4", "L5"]
ENDPOINT_LABEL = 6


# --- データ抽出関数 (前回同様、エラー処理含む) ---
def extract_endpoint_coords(swc_path):
    coords = []
    try:
        with open(swc_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        if int(parts[1]) == ENDPOINT_LABEL:
                            coords.append((float(parts[2]), float(parts[3]), float(parts[4])))
                    except (ValueError, IndexError):
                        continue
    except FileNotFoundError:
        print(f"Warning: File not found {swc_path}")
    except Exception as e:
        print(f"Error reading {swc_path}: {e}")
    return coords


def extract_swc_segments(swc_path):
    nodes = {}
    parents = {}
    try:
        with open(swc_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 7:
                    try:
                        idx = int(parts[0])
                        x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                        parent = int(parts[6])
                        nodes[idx] = (x, y, z)
                        if parent >= 0:
                            parents[idx] = parent
                    except (ValueError, IndexError):
                        continue
    except FileNotFoundError:
        print(f"Warning: File not found {swc_path}")
        return []
    except Exception as e:
        print(f"Error reading {swc_path}: {e}")
        return []
    segments = []
    for idx, parent_id in parents.items():
        if parent_id in nodes and idx in nodes:
            segments.append((nodes[parent_id], nodes[idx]))
    return segments


# --- プロット生成関数（シンプルな全タイプ表示） ---
def create_neuron_plot(segments_by_type, endpoints_by_type, color_map, target_types):
    fig = go.Figure()
    for neuron_type in target_types:
        segments = segments_by_type.get(neuron_type, [])
        endpoints = endpoints_by_type.get(neuron_type, [])
        line_color = color_map.get(neuron_type, "gray")
        if segments:
            xs, ys, zs = [], [], []
            for p, c in segments:
                xs.extend([p[0], c[0], None])
                ys.extend([p[1], c[1], None])
                zs.extend([p[2], c[2], None])
            fig.add_trace(
                go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=line_color, width=2), name=neuron_type, legendgroup=neuron_type)
            )
        if endpoints:
            ex, ey, ez = zip(*endpoints)
            fig.add_trace(
                go.Scatter3d(
                    x=ex,
                    y=ey,
                    z=ez,
                    mode="markers",
                    marker=dict(size=3, color=line_color),
                    name=f"{neuron_type} endpoints",
                    showlegend=False,
                    legendgroup=neuron_type,
                )
            )
    if not fig.data:
        return None
    fig.update_layout(
        title="SWC Neuron 3D Plot (Colored by Type)",
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z", aspectmode="data"),
        legend_title_text="Neuron Type",
    )
    return fig


# --- main 関数 ---
def main():
    plot_endpoint = True
    all_segments_by_type = {t: [] for t in TARGET_TYPES}
    all_endpoints_by_type = {t: [] for t in TARGET_TYPES}
    for neuron_type in TARGET_TYPES:
        swc_dir = RESULTS_DIR / neuron_type / "swc"
        print(f"Processing Type '{neuron_type}' in {swc_dir}...")
        if swc_dir.is_dir():
            swc_files = list(sorted(swc_dir.glob("*.swc")))
            print(f"  Found {len(swc_files)} SWC files.")
            for swc_path in swc_files:
                segments = extract_swc_segments(swc_path)
                all_segments_by_type[neuron_type].extend(segments)
                if plot_endpoint:
                    endpoints = extract_endpoint_coords(swc_path)
                    all_endpoints_by_type[neuron_type].extend(endpoints)
        else:
            print("Directory not found, skipping.")
    print("Creating plot...")
    fig = create_neuron_plot(all_segments_by_type, all_endpoints_by_type, COLOR_MAP, TARGET_TYPES)
    if fig:
        output_filename = "neuron_visualizer.html"
        output_path = RESULTS_DIR.parent / output_filename if RESULTS_DIR.parent else Path(output_filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            pio.write_html(fig, str(output_path), auto_open=False, include_plotlyjs="cdn")
            print(f"Plot saved to: {output_path}")
        except Exception as e:
            print(f"Error saving HTML file: {e}")
    else:
        print("No data to plot.")


if __name__ == "__main__":
    main()
