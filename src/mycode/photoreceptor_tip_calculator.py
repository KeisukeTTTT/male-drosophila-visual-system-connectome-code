import json
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import find_dotenv

RESULTS_DIR = Path(find_dotenv()).parent / "results"
OUTPUT_FILE = RESULTS_DIR / "r1_6/retina_tips.csv"


def parse_swc_file(file_name, data_dir=RESULTS_DIR / "r1_6/swc"):
    file_path = data_dir / file_name
    metadata = {}
    headers = []
    data = []

    try:
        with open(file_path, "r") as file:
            for line in file:
                line = line.strip()
                if line.startswith("#"):
                    if "Meta:" in line:
                        metadata = json.loads(line.split("Meta:")[1].strip())
                    elif ":" in line:
                        key, value = line[1:].split(":", 1)
                        headers.append((key.strip(), value.strip()))
                    else:
                        headers.append(("Comment", line[1:].strip()))
                elif line:
                    values = line.split()
                    data.append(
                        {
                            "PointNo": int(values[0]),
                            "Label": int(values[1]),
                            "X": float(values[2]),
                            "Y": float(values[3]),
                            "Z": float(values[4]),
                            "Radius": float(values[5]),
                            "Parent": int(values[6]),
                        }
                    )
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except json.JSONDecodeError:
        raise ValueError(f"Invalid metadata in file: {file_path}")

    return metadata, headers, pd.DataFrame(data)


def calculate_photoreceptor_tips(retina_df, method="x_axis", all_neuron_df=None):
    if method not in ["x_axis", "all_retina", "each_retina", "all_neurons"]:
        raise ValueError("Invalid method specified")

    if method == "all_neurons" and all_neuron_df is None:
        raise ValueError("all_neuron_df is required for 'all_neurons' method")

    center = {}
    if method == "all_retina":
        center = retina_df[["position_x", "position_y", "position_z"]].mean()
    elif method == "each_retina":
        center = retina_df.groupby("side")[["position_x", "position_y", "position_z"]].mean()
    elif method == "all_neurons":
        center = all_neuron_df[["position_x", "position_y", "position_z"]].mean()

    for root_id in retina_df["root_id"]:
        swc_data = parse_swc_file(f"{root_id}.swc")[2]
        if method == "x_axis":
            tip_point = swc_data.loc[
                swc_data["X"].idxmax() if retina_df.loc[retina_df["root_id"] == root_id, "side"].iloc[0] == "right" else swc_data["X"].idxmin()
            ]
        else:
            if method == "each_retina":
                side = retina_df.loc[retina_df["root_id"] == root_id, "side"].iloc[0]
                c = center.loc[side]
            else:
                c = center
            swc_data["distance_from_center"] = np.sqrt(
                (swc_data["X"] - c["position_x"]) ** 2 + (swc_data["Y"] - c["position_y"]) ** 2 + (swc_data["Z"] - c["position_z"]) ** 2
            )
            tip_point = swc_data.loc[swc_data["distance_from_center"].idxmax()]

        retina_df.loc[retina_df["root_id"] == root_id, ["tip_x", "tip_y", "tip_z"]] = tip_point[["X", "Y", "Z"]].values

    return retina_df


def analyze_retina_neurons():
    df = pd.read_csv("")
    # NOTE: It seems best to use "x_axis" method for photoreceptor tips.
    method = "x_axis"  # or "all_retina", "each_retina", "all_neurons"
    retina = calculate_photoreceptor_tips(retina, method, df)

    retina.to_csv(OUTPUT_FILE, index=False)
    print(f"Results saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    analyze_retina_neurons()
