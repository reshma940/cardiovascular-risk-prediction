import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config as C


_RISK_COLORS = {
    "Low Risk": "#65b9bb",
    "Moderate Risk": "#a68bea",
    "High Risk": "#d87992",
}


def _style_figure(figure, title):
    figure.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font={"color": "#55516f", "family": "Inter, sans-serif"},
        colorway=["#8068df", "#a68bea", "#6a9de8", "#d48bdc", "#65b9bb"],
        height=620,
        margin={"l": 8, "r": 8, "t": 58, "b": 8},
        legend={"bgcolor": "rgba(0,0,0,0)"},
    )
    figure.update_scenes(
        bgcolor="rgba(255,255,255,0)",
        xaxis={"backgroundcolor": "rgba(255,255,255,0)", "gridcolor": "#e9e5f4", "color": "#746d90"},
        yaxis={"backgroundcolor": "rgba(255,255,255,0)", "gridcolor": "#e9e5f4", "color": "#746d90"},
        zaxis={"backgroundcolor": "rgba(255,255,255,0)", "gridcolor": "#e9e5f4", "color": "#746d90"},
    )
    return figure


def _observed_target_labels(dataframe, target_column):
    if target_column not in dataframe:
        return None

    values = dataframe[target_column]
    if target_column == C.DATASET_TARGET_COLUMN:
        numeric_values = pd.to_numeric(values, errors="coerce")
        return numeric_values.map(
            lambda value: (
                "Missing target"
                if pd.isna(value)
                else "Disease label" if value > 0 else "No disease label"
            )
        )
    return values.astype("string").fillna("Missing target")


def patient_feature_scatter(dataframe, target_column):
    required = ("age", "chol", "trestbps")
    missing = [column for column in required if column not in dataframe]
    if missing:
        raise ValueError(
            "The 3D patient-feature view requires these columns: "
            + ", ".join(missing)
        )

    columns = list(required)
    labels = _observed_target_labels(dataframe, target_column)
    chart_data = dataframe.loc[:, columns].copy()
    if labels is not None:
        chart_data["Observed target label"] = labels
        columns.append("Observed target label")
    chart_data = chart_data.dropna(subset=list(required))
    if chart_data.empty:
        raise ValueError("No complete rows are available for the selected 3D features.")

    figure = px.scatter_3d(
        chart_data,
        x="age",
        y="chol",
        z="trestbps",
        color="Observed target label" if labels is not None else None,
        color_discrete_map={
            "No disease label": "#65b9bb",
            "Disease label": "#d87992",
        },
        hover_data=columns,
        labels={
            "age": C.LABELS.get("age", "Age"),
            "chol": C.LABELS.get("chol", "Cholesterol"),
            "trestbps": C.LABELS.get("trestbps", "Blood pressure"),
        },
        opacity=0.82,
    )
    return _style_figure(figure, "Observed dataset records · age, cholesterol, blood pressure")


def feature_relationship_scatter(dataframe, features, target_column):
    if len(features) != 3 or len(set(features)) != 3:
        raise ValueError("Choose three distinct numeric features for the 3D explorer.")
    missing = [column for column in features if column not in dataframe]
    if missing:
        raise ValueError("Selected columns are not available: " + ", ".join(missing))

    chart_data = dataframe.loc[:, list(features)].copy()
    for column in features:
        chart_data[column] = pd.to_numeric(chart_data[column], errors="coerce")
    labels = _observed_target_labels(dataframe, target_column)
    color_column = None
    if labels is not None:
        color_column = "Observed target label"
        chart_data[color_column] = labels
    chart_data = chart_data.dropna(subset=list(features))
    if chart_data.empty:
        raise ValueError("No complete rows are available for these features.")

    figure = px.scatter_3d(
        chart_data,
        x=features[0],
        y=features[1],
        z=features[2],
        color=color_column,
        color_discrete_map={
            "No disease label": "#65b9bb",
            "Disease label": "#d87992",
        },
        hover_data=list(features) + ([color_column] if color_column else []),
        opacity=0.8,
    )
    return _style_figure(figure, "Interactive 3D feature relationship explorer")


def model_output_scatter(dataframe, model, target_column):
    required_features = list(C.FEATURES)
    missing_features = [column for column in required_features if column not in dataframe]
    required_axes = ("age", "chol", "trestbps")
    missing_axes = [column for column in required_axes if column not in dataframe]
    if missing_features or missing_axes:
        missing = sorted(set(missing_features + missing_axes))
        raise ValueError(
            "Model-output visualization requires the existing model inputs: "
            + ", ".join(missing)
        )

    probabilities = model.predict_proba(dataframe[required_features])[:, 1]
    outputs = pd.DataFrame({
        column: dataframe[column]
        for column in required_axes
    })
    outputs["Model-output probability"] = probabilities
    outputs["Model-output category"] = [
        f"{C.risk_category(float(probability))} Risk"
        for probability in probabilities
    ]
    labels = _observed_target_labels(dataframe, target_column)
    if labels is not None:
        outputs["Observed target label"] = labels
    outputs = outputs.dropna(subset=list(required_axes))
    if outputs.empty:
        raise ValueError("No complete records are available for the 3D model-output view.")

    hover = ["Model-output probability"]
    if "Observed target label" in outputs:
        hover.append("Observed target label")
    figure = px.scatter_3d(
        outputs,
        x="age",
        y="chol",
        z="trestbps",
        color="Model-output category",
        color_discrete_map=_RISK_COLORS,
        hover_data=hover,
        labels={
            "age": C.LABELS.get("age", "Age"),
            "chol": C.LABELS.get("chol", "Cholesterol"),
            "trestbps": C.LABELS.get("trestbps", "Blood pressure"),
        },
        opacity=0.82,
    )
    return _style_figure(
        figure,
        "Model outputs on existing dataset records · not clinical risk",
    )


def heart_anatomy_figure(highlight_structure: str | None = None):
    figure = go.Figure()
    outline_angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    outline_x = 0.065 * 16 * np.sin(outline_angles) ** 3
    outline_y = 0.065 * (
        13 * np.cos(outline_angles)
        - 5 * np.cos(2 * outline_angles)
        - 2 * np.cos(3 * outline_angles)
        - np.cos(4 * outline_angles)
    )
    outline_count = len(outline_angles)
    front_indices = np.arange(outline_count)
    back_indices = front_indices + outline_count
    next_indices = (front_indices + 1) % outline_count
    front_center = outline_count * 2
    back_center = front_center + 1
    figure.add_trace(go.Mesh3d(
        x=np.concatenate([outline_x, outline_x, [0, 0]]),
        y=np.concatenate([outline_y, outline_y, [-0.05, -0.05]]),
        z=np.concatenate([
            np.full(outline_count, 0.27),
            np.full(outline_count, -0.38),
            [0.27, -0.38],
        ]),
        i=np.concatenate([
            front_indices,
            back_indices,
            front_indices,
            next_indices,
        ]),
        j=np.concatenate([
            next_indices,
            (next_indices + outline_count),
            back_indices,
            back_indices,
        ]),
        k=np.concatenate([
            np.full(outline_count, front_center),
            np.full(outline_count, back_center),
            next_indices,
            (next_indices + outline_count),
        ]),
        color="#b95d68",
        opacity=0.38,
        flatshading=False,
        lighting={"ambient": 0.75, "diffuse": 0.55, "specular": 0.12},
        name="Heart outer silhouette · schematic",
        hovertemplate="Heart outer silhouette · schematic<extra></extra>",
        showscale=False,
    ))

    chambers = [
        ("Right atrium", (-0.48, 0.52, 0.02), (0.39, 0.39, 0.28), "#d68787"),
        ("Left atrium", (0.43, 0.55, -0.05), (0.37, 0.35, 0.27), "#e29c95"),
        ("Right ventricle", (-0.38, -0.36, 0.02), (0.45, 0.62, 0.34), "#c96261"),
        ("Left ventricle", (0.38, -0.40, -0.04), (0.40, 0.67, 0.35), "#d65f60"),
    ]

    azimuth = np.linspace(0, 2 * np.pi, 56)
    polar = np.linspace(0, np.pi, 36)
    azimuth_grid, polar_grid = np.meshgrid(azimuth, polar)

    for name, center, radii, color in chambers:
        x = center[0] + radii[0] * np.sin(polar_grid) * np.cos(azimuth_grid)
        y = center[1] + radii[1] * np.sin(polar_grid) * np.sin(azimuth_grid)
        z = center[2] + radii[2] * np.cos(polar_grid)
        figure.add_trace(go.Surface(
            x=x,
            y=y,
            z=z,
            surfacecolor=np.zeros_like(z),
            colorscale=[[0, color], [1, color]],
            cmin=0,
            cmax=1,
            showscale=False,
            opacity=0.98 if highlight_structure in (None, name) else 0.2,
            name=name,
            hovertemplate=f"{name}<extra></extra>",
            lighting={
                "ambient": 0.8,
                "diffuse": 0.65,
                "specular": 0.1,
                "roughness": 0.8,
            },
        ))

    vessels = [
        (
            "Aorta",
            [(0.16, 0.02, 0.18), (0.18, 0.45, 0.21), (0.18, 0.86, 0.2),
             (0.31, 1.1, 0.16), (0.57, 1.12, 0.1), (0.83, 0.98, 0.04)],
            "#d85f57",
            15,
        ),
        (
            "Pulmonary artery",
            [(-0.2, -0.06, 0.3), (-0.25, 0.35, 0.34), (-0.18, 0.72, 0.32),
             (0.02, 0.9, 0.26), (0.34, 0.88, 0.18), (0.62, 0.76, 0.1)],
            "#568ed1",
            13,
        ),
        (
            "Superior vena cava",
            [(-0.5, 1.5, -0.02), (-0.5, 1.12, 0.01), (-0.48, 0.85, 0.06)],
            "#5798da",
            11,
        ),
        (
            "Inferior vena cava",
            [(-0.47, -1.48, -0.02), (-0.48, -1.02, 0.01), (-0.48, -0.72, 0.06)],
            "#5798da",
            11,
        ),
    ]

    for name, points, color, width in vessels:
        figure.add_trace(go.Scatter3d(
            x=[point[0] for point in points],
            y=[point[1] for point in points],
            z=[point[2] for point in points],
            mode="lines",
            line={"color": color, "width": width},
            opacity=1.0 if highlight_structure in (None, name) else 0.2,
            name=name,
            hovertemplate=f"{name}<extra></extra>",
            showlegend=False,
        ))

    coronary_paths = [
        [(-0.46, 0.02, 0.35), (-0.62, -0.25, 0.37), (-0.48, -0.54, 0.37),
         (-0.19, -0.76, 0.33)],
        [(-0.08, 0.13, 0.4), (0.0, -0.1, 0.43), (0.02, -0.48, 0.41),
         (0.15, -0.88, 0.33)],
        [(0.02, 0.16, 0.4), (0.29, 0.22, 0.37), (0.55, 0.06, 0.33),
         (0.65, -0.17, 0.29)],
    ]
    for index, points in enumerate(coronary_paths):
        figure.add_trace(go.Scatter3d(
            x=[point[0] for point in points],
            y=[point[1] for point in points],
            z=[point[2] for point in points],
            mode="lines",
            line={"color": "#3976ba", "width": 5},
            opacity=(
                1.0
                if highlight_structure in (None, "Coronary arteries")
                else 0.2
            ),
            name="Coronary arteries",
            hovertemplate="Coronary arteries<extra></extra>",
            showlegend=index == 0,
        ))

    valves = [
        ("Tricuspid valve", -0.18, 0.02),
        ("Pulmonary valve", -0.12, 0.34),
        ("Mitral valve", 0.34, 0.04),
        ("Aortic valve", 0.2, 0.35),
    ]
    ring_angles = np.linspace(0, 2 * np.pi, 40)
    for name, center_x, center_y in valves:
        figure.add_trace(go.Scatter3d(
            x=center_x + 0.095 * np.cos(ring_angles),
            y=center_y + 0.075 * np.sin(ring_angles),
            z=np.full_like(ring_angles, 0.5),
            mode="lines",
            line={"color": "#f0b879", "width": 3},
            opacity=1.0 if highlight_structure in (None, name) else 0.2,
            name=name,
            hovertemplate=f"{name}<extra></extra>",
            showlegend=False,
        ))

    figure.add_trace(go.Scatter3d(
        x=[-0.63, 0.62, -0.66, 0.65],
        y=[0.65, 0.66, -0.42, -0.46],
        z=[0.4, 0.34, 0.47, 0.44],
        mode="text",
        text=["RIGHT<br>ATRIUM", "LEFT<br>ATRIUM",
              "RIGHT<br>VENTRICLE", "LEFT<br>VENTRICLE"],
        textfont={"size": 13, "color": "#51418c", "family": "Arial"},
        showlegend=False,
        hoverinfo="skip",
    ))
    figure.update_layout(
        title={
            "text": (
                "Interactive 3D Heart Anatomy · Educational Schematic"
                if highlight_structure is None
                else (
                    "Interactive 3D Heart Anatomy · Highlighted: "
                    + highlight_structure
                )
            ),
            "font": {"size": 20, "color": "#51418c"},
        },
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font={"color": "#55516f", "family": "Inter, sans-serif"},
        height=720,
        margin={"l": 4, "r": 4, "t": 58, "b": 4},
        showlegend=False,
        scene={
            "bgcolor": "rgba(255,255,255,0)",
            "aspectmode": "manual",
            "aspectratio": {"x": 1.35, "y": 1.3, "z": 0.65},
            "camera": {"eye": {"x": 0.05, "y": 0.12, "z": 1.6}},
            "xaxis": {"visible": False, "range": [-1.4, 1.4]},
            "yaxis": {"visible": False, "range": [-1.65, 1.65]},
            "zaxis": {"visible": False, "range": [-0.75, 0.85]},
        },
    )
    return figure


_CIRCULATION_NODES = (
    ("Body tissues", 0.0, -1.55, 0.0, "#94A8BA"),
    ("Vena cava", -0.75, -1.05, 0.1, "#62B5E5"),
    ("Right atrium", -0.9, -0.42, 0.2, "#62B5E5"),
    ("Right ventricle", -0.68, 0.2, 0.3, "#62B5E5"),
    ("Pulmonary artery", -0.4, 0.82, 0.2, "#62B5E5"),
    ("Lungs", 0.0, 1.38, 0.0, "#94A8BA"),
    ("Pulmonary veins", 0.4, 0.82, -0.2, "#EF6F78"),
    ("Left atrium", 0.68, 0.2, -0.3, "#EF6F78"),
    ("Left ventricle", 0.9, -0.42, -0.35, "#EF6F78"),
    ("Aorta", 0.75, -1.05, -0.15, "#EF6F78"),
)
_DEOXYGENATED_PATH = (0, 1, 2, 3, 4, 5)
_OXYGENATED_PATH = (5, 6, 7, 8, 9, 0)


def cardiac_blood_flow_figure(highlight_structure: str | None = None):
    figure = go.Figure()
    paths = (
        (_DEOXYGENATED_PATH, "Deoxygenated blood · toward lungs", "#5798da"),
        (_OXYGENATED_PATH, "Oxygenated blood · toward body", "#d87992"),
    )
    for path, name, color in paths:
        nodes = [_CIRCULATION_NODES[index] for index in path]
        figure.add_trace(go.Scatter3d(
            x=[node[1] for node in nodes],
            y=[node[2] for node in nodes],
            z=[node[3] for node in nodes],
            mode="lines",
            line={"color": color, "width": 9},
            name=name,
            hovertemplate=f"{name}<extra></extra>",
        ))

    highlight_names = {
        "Superior vena cava": "Vena cava",
        "Inferior vena cava": "Vena cava",
    }
    emphasized_name = highlight_names.get(highlight_structure, highlight_structure)
    figure.add_trace(go.Scatter3d(
        x=[node[1] for node in _CIRCULATION_NODES],
        y=[node[2] for node in _CIRCULATION_NODES],
        z=[node[3] for node in _CIRCULATION_NODES],
        mode="markers+text",
        marker={
            "size": [
                16 if node[0] == emphasized_name else 9
                for node in _CIRCULATION_NODES
            ],
            "color": [
                "#8068df" if node[0] == emphasized_name else node[4]
                for node in _CIRCULATION_NODES
            ],
            "line": {"color": "#ffffff", "width": 1},
        },
        text=[node[0] for node in _CIRCULATION_NODES],
        textposition=[
            "bottom center", "bottom left", "middle left", "middle left",
            "top left", "top center", "top right", "middle right",
            "middle right", "bottom right",
        ],
        textfont={"size": 11, "color": "#51418c"},
        name="Blood-flow pathway",
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))
    figure.update_layout(
        title="3D Blood-Flow Pathway · Educational Schematic",
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font={"color": "#55516f", "family": "Inter, sans-serif"},
        height=590,
        margin={"l": 4, "r": 4, "t": 58, "b": 4},
        legend={"orientation": "h", "y": -0.08},
        scene={
            "bgcolor": "rgba(255,255,255,0)",
            "aspectmode": "manual",
            "aspectratio": {"x": 1.15, "y": 1.8, "z": 0.8},
            "camera": {"eye": {"x": 1.7, "y": 1.9, "z": 1.25}},
            "xaxis": {"visible": False, "range": [-1.6, 1.6]},
            "yaxis": {"visible": False, "range": [-1.9, 1.8]},
            "zaxis": {"visible": False, "range": [-0.8, 0.8]},
        },
    )
    return figure


def animated_blood_flow_figure():
    figure = go.Figure()
    paths = (
        (_DEOXYGENATED_PATH, "Deoxygenated blood", "#5798da"),
        (_OXYGENATED_PATH, "Oxygenated blood", "#d87992"),
    )
    for path, name, color in paths:
        nodes = [_CIRCULATION_NODES[index] for index in path]
        figure.add_trace(go.Scatter(
            x=[node[1] for node in nodes],
            y=[node[2] for node in nodes],
            mode="lines",
            line={"color": color, "width": 8},
            name=name,
            hovertemplate=f"{name}<extra></extra>",
        ))

    figure.add_trace(go.Scatter(
        x=[node[1] for node in _CIRCULATION_NODES],
        y=[node[2] for node in _CIRCULATION_NODES],
        mode="markers+text",
        marker={
            "size": 18,
            "color": [node[4] for node in _CIRCULATION_NODES],
            "line": {"color": "#ffffff", "width": 1},
        },
        text=[node[0] for node in _CIRCULATION_NODES],
        textposition=[
            "bottom center", "bottom left", "middle left", "middle left",
            "top left", "top center", "top right", "middle right",
            "middle right", "bottom right",
        ],
        textfont={"size": 12, "color": "#51418c"},
        name="Structures",
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))

    for path, name, color in paths:
        first_node = _CIRCULATION_NODES[path[0]]
        figure.add_trace(go.Scatter(
            x=[first_node[1]],
            y=[first_node[2]],
            mode="markers",
            marker={
                "size": 19,
                "color": color,
                "line": {"color": "#ffffff", "width": 2},
            },
            name=name,
            hovertemplate=f"{name}<extra></extra>",
            showlegend=False,
        ))

    particle_trace_indices = (3, 4)
    figure.frames = [
        go.Frame(
            name=str(frame_index),
            data=[
                go.Scatter(
                    x=[_CIRCULATION_NODES[path[frame_index]][1]],
                    y=[_CIRCULATION_NODES[path[frame_index]][2]],
                )
                for path, _, _ in paths
            ],
            traces=particle_trace_indices,
        )
        for frame_index in range(len(_DEOXYGENATED_PATH))
    ]
    figure.update_layout(
        title="Blood Flow Through the Heart · Educational Animation",
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font={"color": "#55516f", "family": "Inter, sans-serif"},
        height=510,
        margin={"l": 15, "r": 15, "t": 58, "b": 55},
        xaxis={"visible": False, "range": [-1.6, 1.6], "scaleanchor": "y", "gridcolor": "#e9e5f4"},
        yaxis={"visible": False, "range": [-1.9, 1.8], "gridcolor": "#e9e5f4"},
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "x": 0.02,
            "y": -0.12,
            "buttons": [
                {
                    "label": "Play",
                    "method": "animate",
                    "args": [
                        None,
                        {
                            "frame": {"duration": 850, "redraw": True},
                            "fromcurrent": True,
                        },
                    ],
                },
                {
                    "label": "Pause",
                    "method": "animate",
                    "args": [
                        [None],
                        {
                            "mode": "immediate",
                            "frame": {"duration": 0, "redraw": False},
                        },
                    ],
                },
            ],
        }],
        sliders=[{
            "active": 0,
            "x": 0.22,
            "y": -0.12,
            "len": 0.74,
            "steps": [
                {
                    "label": str(frame_index + 1),
                    "method": "animate",
                    "args": [
                        [str(frame_index)],
                        {
                            "mode": "immediate",
                            "frame": {"duration": 0, "redraw": True},
                        },
                    ],
                }
                for frame_index in range(len(_DEOXYGENATED_PATH))
            ],
        }],
    )
    return figure
