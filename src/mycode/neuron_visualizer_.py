# updatemenus を使うコード案

import os
from pathlib import Path

import pandas as pd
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


def extract_max_x2z2_point(swc_path):
    """SWCファイルからx²+z²が最大の点を見つける"""
    max_value = -1
    max_point = None
    try:
        with open(swc_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
                        x2z2_value = x * x + z * z
                        if x2z2_value > max_value:
                            max_value = x2z2_value
                            max_point = (x, y, z)
                    except (ValueError, IndexError):
                        continue
    except FileNotFoundError:
        print(f"Warning: File not found {swc_path}")
    except Exception as e:
        print(f"Error reading {swc_path}: {e}")
    return max_point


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


def create_max_x2z2_only_plot(max_x2z2_by_type, color_map, target_types):
    """x²+z²最大点のみをプロットする"""
    fig = go.Figure()

    for neuron_type in target_types:
        if not neuron_type.startswith("L"):
            continue

        max_points = max_x2z2_by_type.get(neuron_type, [])
        line_color = color_map.get(neuron_type, "gray")

        if max_points:
            mx, my, mz = zip(*max_points)
            fig.add_trace(
                go.Scatter3d(
                    x=mx,
                    y=my,
                    z=mz,
                    mode="markers",
                    marker=dict(size=5, color=line_color, line=dict(color="black", width=1)),
                    name=f"{neuron_type} max x²+z²",
                    showlegend=True,
                )
            )

    if not fig.data:
        return None

    fig.update_layout(
        title="L1-L5 Neurons: Max x²+z² Points Only",
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z", aspectmode="data", camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))),
        legend_title_text="Neuron Type",
        # width=800,
        # height=600,
    )
    return fig


# --- プロット生成関数（シンプルな全タイプ表示） ---
def create_neuron_plot(segments_by_type, endpoints_by_type, max_x2z2_by_type, color_map, target_types):
    fig = go.Figure()
    for neuron_type in target_types:
        segments = segments_by_type.get(neuron_type, [])
        endpoints = endpoints_by_type.get(neuron_type, [])
        max_points = max_x2z2_by_type.get(neuron_type, [])
        line_color = color_map.get(neuron_type, "gray")

        if segments:
            xs, ys, zs = [], [], []
            for p, c in segments:
                xs.extend([p[0], c[0], None])
                ys.extend([p[1], c[1], None])
                zs.extend([p[2], c[2], None])
            fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=line_color, width=2), name=neuron_type))

        if endpoints:
            ex, ey, ez = zip(*endpoints)
            fig.add_trace(
                go.Scatter3d(
                    x=ex, y=ey, z=ez, mode="markers", marker=dict(size=3, color=line_color), name=f"{neuron_type} endpoints", showlegend=False
                )
            )

        # x²+z²最大点をプロット（L1-L5のみ）
        if neuron_type.startswith("L") and max_points:
            mx, my, mz = zip(*max_points)
            fig.add_trace(
                go.Scatter3d(
                    x=mx,
                    y=my,
                    z=mz,
                    mode="markers",
                    marker=dict(size=8, color="gold", symbol="diamond", line=dict(color="black", width=1)),
                    name=f"{neuron_type} max x²+z²",
                    showlegend=True,
                )
            )

    if not fig.data:
        return None

    fig.update_layout(
        title="SWC Neuron 3D Plot (Colored by Type) with Max x²+z² Points",
        scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z", aspectmode="data"),
        legend_title_text="Neuron Type",
    )
    return fig


def save_max_x2z2_to_csv(max_x2z2_data, neurons_csv_path, output_csv_path):
    """x²+z²最大点の情報をCSVに保存する"""
    try:
        # 既存のneurons.csvを読み込み
        df = pd.read_csv(neurons_csv_path, low_memory=False)

        # x²+z²最大点の情報を新しい列として追加
        df["max_x2z2_x"] = None
        df["max_x2z2_y"] = None
        df["max_x2z2_z"] = None
        df["max_x2z2_value"] = None

        # データを更新
        for body_id, (x, y, z) in max_x2z2_data.items():
            mask = df["bodyId"] == body_id
            df.loc[mask, "max_x2z2_x"] = x
            df.loc[mask, "max_x2z2_y"] = y
            df.loc[mask, "max_x2z2_z"] = z
            df.loc[mask, "max_x2z2_value"] = x * x + z * z

        # 新しいCSVファイルとして保存
        df.to_csv(output_csv_path, index=False)
        print(f"Max x²+z² data saved to: {output_csv_path}")

        # L1-L5ニューロンの統計を表示
        l_neurons = df[df["type"].str.startswith("L", na=False) & df["max_x2z2_value"].notna()]
        if not l_neurons.empty:
            print("\nL1-L5ニューロンのx²+z²最大値統計:")
            for neuron_type in ["L1", "L2", "L3", "L4", "L5"]:
                type_data = l_neurons[l_neurons["type"] == neuron_type]
                if not type_data.empty:
                    max_val = type_data["max_x2z2_value"].max()
                    count = len(type_data)
                    print(f"  {neuron_type}: {count}個のニューロン, 最大値: {max_val:.2f}")

    except Exception as e:
        print(f"Error saving CSV file: {e}")


# --- main 関数 ---
def main():
    plot_endpoint = True
    all_segments_by_type = {t: [] for t in TARGET_TYPES}
    all_endpoints_by_type = {t: [] for t in TARGET_TYPES}
    all_max_x2z2_by_type = {t: [] for t in TARGET_TYPES}
    max_x2z2_data = {}  # bodyId -> (x, y, z) mapping for CSV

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

                # L1-L5ニューロンについてx²+z²最大点を取得
                if neuron_type.startswith("L"):
                    max_point = extract_max_x2z2_point(swc_path)
                    if max_point:
                        all_max_x2z2_by_type[neuron_type].append(max_point)
                        x, y, z = max_point
                        # ファイル名からbodyIdを抽出（拡張子を除く）
                        body_id = int(swc_path.stem)
                        max_x2z2_data[body_id] = (x, y, z)
                        print(f"  {swc_path.name}: max x²+z² = {x * x + z * z:.2f} at ({x:.1f}, {y:.1f}, {z:.1f})")
        else:
            print("Directory not found, skipping.")

    # CSVファイルにx²+z²最大点情報を保存
    neurons_csv_path = Path(__file__).parent / "neurons.csv"
    output_csv_path = Path(__file__).parent / "neurons_with_max_x2z2.csv"
    if max_x2z2_data:
        save_max_x2z2_to_csv(max_x2z2_data, neurons_csv_path, output_csv_path)

    print("Creating plot...")
    fig = create_neuron_plot(all_segments_by_type, all_endpoints_by_type, all_max_x2z2_by_type, COLOR_MAP, TARGET_TYPES)
    if fig:
        output_filename = "neuron_visualizer.html"
        output_path = RESULTS_DIR.parent / output_filename if RESULTS_DIR.parent else Path(output_filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            pio.write_html(fig, str(output_path), auto_open=False, include_plotlyjs="cdn")
            print(f"Full plot saved to: {output_path}")
        except Exception as e:
            print(f"Error saving HTML file: {e}")
    else:
        print("No data to plot.")

    # x²+z²最大点のみのプロットを作成
    print("Creating max x²+z² points only plot...")
    max_points_fig = create_max_x2z2_only_plot(all_max_x2z2_by_type, COLOR_MAP, TARGET_TYPES)
    if max_points_fig:
        max_points_filename = "neuron_max_x2z2_points.html"
        max_points_output_path = RESULTS_DIR.parent / max_points_filename if RESULTS_DIR.parent else Path(max_points_filename)
        max_points_output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            pio.write_html(max_points_fig, str(max_points_output_path), auto_open=False, include_plotlyjs="cdn")
            print(f"Max x²+z² points plot saved to: {max_points_output_path}")
        except Exception as e:
            print(f"Error saving max points HTML file: {e}")
    else:
        print("No max x²+z² points data to plot.")


if __name__ == "__main__":
    main()
