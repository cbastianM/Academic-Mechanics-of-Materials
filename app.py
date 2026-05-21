import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import numpy as np
from Pynite import FEModel3D
from datetime import datetime
import pandas as pd

st.set_page_config(
    page_title="Academic Mechanics of Materials",
    layout="wide",
    page_icon="🏗️",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────
# 🎨 Estilos CSS personalizados
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    :root {
        --primary-color: #1e3a5f;
        --secondary-color: #3498db;
        --accent-color: #e74c3c;
        --success-color: #27ae60;
        --bg-light: #f8f9fa;
        --text-color: #2c3e50;
    }
    h1, h2, h3 {
        color: var(--primary-color);
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .stButton > button[kind="primary"] {
        background-color: var(--secondary-color);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 20px;
        font-weight: 500;
    }
    [data-testid="stSidebar"] {
        background-color: #f0f2f6;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        background-color: #e8e8e8;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #d0d0d0;
    }
    .stTabs [aria-selected="true"] {
        background-color: var(--secondary-color) !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# 🧠 Estado de sesion
# ──────────────────────────────────────────────────────────────
if "beam_data" not in st.session_state:
    st.session_state.beam_data = {
        "version": "3.0.0",
        "name": "Nuevo Proyecto",
        "created": datetime.now().isoformat(),
        "units": {"length": "m", "force": "kN", "moment": "kN·m"},
        "materials": {"E_default": 200e6, "A_default": 0.01, "I_default": 5e-5, "k_shear": 1.0},
        "beam": {
            "nodes": [],
            "elements": [],
            "supports": [],
            "loads": {"point": [], "distributed": []}
        }
    }

if "solved_model" not in st.session_state:
    st.session_state.solved_model = None

if "history" not in st.session_state:
    st.session_state.history = []

if "history_index" not in st.session_state:
    st.session_state.history_index = -1

data = st.session_state.beam_data["beam"]
materials = st.session_state.beam_data["materials"]

# ──────────────────────────────────────────────────────────────
# 📁 Funciones de historial (Undo/Redo)
# ──────────────────────────────────────────────────────────────
def save_to_history():
    snapshot = json.dumps(st.session_state.beam_data)
    if st.session_state.history_index < len(st.session_state.history) - 1:
        st.session_state.history = st.session_state.history[:st.session_state.history_index + 1]
    st.session_state.history.append(snapshot)
    st.session_state.history_index = len(st.session_state.history) - 1
    if len(st.session_state.history) > 50:
        st.session_state.history.pop(0)
        st.session_state.history_index -= 1

def undo():
    if st.session_state.history_index > 0:
        st.session_state.history_index -= 1
        st.session_state.beam_data = json.loads(st.session_state.history[st.session_state.history_index])
        st.session_state.solved_model = None
        st.rerun()

def redo():
    if st.session_state.history_index < len(st.session_state.history) - 1:
        st.session_state.history_index += 1
        st.session_state.beam_data = json.loads(st.session_state.history[st.session_state.history_index])
        st.session_state.solved_model = None
        st.rerun()

if not st.session_state.history:
    save_to_history()

# ──────────────────────────────────────────────────────────────
# 🔧 Funciones utilitarias
# ──────────────────────────────────────────────────────────────
def auto_generate_elements():
    data["elements"] = []
    data["nodes"].sort(key=lambda n: n["x"])
    for i, n in enumerate(data["nodes"]):
        n["id"] = i + 1
    for i in range(len(data["nodes"]) - 1):
        n1, n2 = data["nodes"][i]["id"], data["nodes"][i + 1]["id"]
        data["elements"].append({
            "id": i + 1,
            "start_node": n1,
            "end_node": n2,
            "E": materials["E_default"],
            "A": materials["A_default"],
            "I": materials["I_default"]
        })

def add_node(x):
    new_id = len(data["nodes"]) + 1
    data["nodes"].append({"id": new_id, "x": float(x)})
    auto_generate_elements()
    st.session_state.solved_model = None
    save_to_history()

def remove_node(node_id):
    data["nodes"] = [nd for nd in data["nodes"] if nd["id"] != node_id]
    data["supports"] = [s for s in data["supports"] if s["node_id"] != node_id]
    data["loads"]["point"] = [l for l in data["loads"]["point"] if l["node_id"] != node_id]
    data["loads"]["distributed"] = [
        l for l in data["loads"]["distributed"]
        if l["start_node"] != node_id and l["end_node"] != node_id
    ]
    auto_generate_elements()
    st.session_state.solved_model = None
    save_to_history()

def add_support(node_id, support_type):
    if not any(s["node_id"] == node_id for s in data["supports"]):
        data["supports"].append({"node_id": node_id, "type": support_type})
        st.session_state.solved_model = None
        save_to_history()
        return True
    return False

def remove_support(node_id):
    data["supports"] = [sup for sup in data["supports"] if sup["node_id"] != node_id]
    st.session_state.solved_model = None
    save_to_history()

def add_point_load(node_id, fy):
    data["loads"]["point"].append({"node_id": node_id, "fx": 0.0, "fy": float(fy), "mz": 0.0})
    st.session_state.solved_model = None
    save_to_history()

def add_distributed_load(start_node, end_node, w_start, w_end):
    data["loads"]["distributed"].append({
        "start_node": start_node,
        "end_node": end_node,
        "w_start": float(w_start),
        "w_end": float(w_end),
        "direction": "y"
    })
    st.session_state.solved_model = None
    save_to_history()

def remove_point_load(index):
    data["loads"]["point"].pop(index)
    st.session_state.solved_model = None
    save_to_history()

def remove_distributed_load(index):
    data["loads"]["distributed"].pop(index)
    st.session_state.solved_model = None
    save_to_history()

# ──────────────────────────────────────────────────────────────
# Constructor del modelo PyNite
# ──────────────────────────────────────────────────────────────
def _combo_value(values, combo="Combo 1"):
    if isinstance(values, dict):
        if combo in values:
            return float(values[combo])
        if values:
            return float(next(iter(values.values())))
        return 0.0
    return float(values or 0.0)


class PyNiteBeamModel:
    def __init__(self, beam_data):
        self.data = beam_data
        self.model = FEModel3D()
        self.node_names = {}
        self.member_names = {}
        self.member_lengths = {}
        self.reaction_force = {}
        self._build()

    def _node_name(self, node_id):
        return f"N{node_id}"

    def _member_name(self, element_id):
        return f"M{element_id}"

    def _node_by_id(self, node_id):
        return next((n for n in self.data["nodes"] if n["id"] == node_id), None)

    def _build(self):
        for node in self.data["nodes"]:
            name = self._node_name(node["id"])
            self.node_names[node["id"]] = name
            self.model.add_node(name, float(node["x"]), 0.0, 0.0)

        for e in self.data["elements"]:
            n1 = self._node_by_id(e["start_node"])
            n2 = self._node_by_id(e["end_node"])
            if not n1 or not n2:
                continue

            element_id = e["id"]
            member_name = self._member_name(element_id)
            material_name = f"Mat{element_id}"
            section_name = f"Sec{element_id}"

            E = float(e["E"])
            A = float(e["A"])
            I = float(e["I"])
            G = E / (2 * (1 + 0.3))
            J = max(2 * I, 1e-12)

            self.model.add_material(material_name, E, G, 0.3, 0.0)
            self.model.add_section(section_name, A, I, I, J)
            self.model.add_member(
                member_name,
                self._node_name(e["start_node"]),
                self._node_name(e["end_node"]),
                material_name,
                section_name,
            )
            self.member_names[element_id] = member_name
            self.member_lengths[member_name] = abs(float(n2["x"]) - float(n1["x"]))

        for support in self.data["supports"]:
            node_name = self._node_name(support["node_id"])
            if support["type"] == "Empotrado":
                self.model.def_support(node_name, True, True, True, True, True, True)
            elif support["type"] == "Articulado":
                self.model.def_support(node_name, True, True, True, True, True, False)
            elif support["type"] == "Rodillo":
                self.model.def_support(node_name, False, True, True, True, True, False)

        for pl in self.data["loads"]["point"]:
            node_name = self._node_name(pl["node_id"])
            if pl.get("fx", 0):
                self.model.add_node_load(node_name, "FX", float(pl["fx"]))
            if pl.get("fy", 0):
                self.model.add_node_load(node_name, "FY", float(pl["fy"]))
            if pl.get("mz", 0):
                self.model.add_node_load(node_name, "MZ", float(pl["mz"]))

        for dl in self.data["loads"]["distributed"]:
            self._add_distributed_load(dl)

    def _add_distributed_load(self, dl):
        n_start = self._node_by_id(dl["start_node"])
        n_end = self._node_by_id(dl["end_node"])
        if not n_start or not n_end:
            return

        x_start = float(n_start["x"])
        x_end = float(n_end["x"])
        if x_start == x_end:
            return
        x_min, x_max = sorted([x_start, x_end])

        def q_at(x):
            ratio = (x - x_start) / (x_end - x_start)
            return float(dl["w_start"]) + ratio * (float(dl["w_end"]) - float(dl["w_start"]))

        for e in self.data["elements"]:
            n1 = self._node_by_id(e["start_node"])
            n2 = self._node_by_id(e["end_node"])
            if not n1 or not n2:
                continue
            ex1, ex2 = sorted([float(n1["x"]), float(n2["x"])])
            if ex1 >= x_min and ex2 <= x_max:
                member_name = self.member_names.get(e["id"])
                if member_name:
                    self.model.add_member_dist_load(member_name, "FY", q_at(ex1), q_at(ex2), 0, ex2 - ex1)

    def solve(self, k_shear=1.0):
        self.model.analyze_linear(log=False)
        self.reaction_force = {}
        for support in self.data["supports"]:
            node_id = support["node_id"]
            node = self.model.nodes[self._node_name(node_id)]
            self.reaction_force[node_id] = {
                "Fx": _combo_value(node.RxnFX),
                "Fy": _combo_value(node.RxnFY),
                "M": _combo_value(node.RxnMZ),
            }

        self.k_shear = k_shear
        self._compute_all_diagrams()

    def _compute_all_diagrams(self):
        self.all_x = np.array([])
        self.all_V = np.array([])
        self.all_M = np.array([])
        self.all_theta = np.array([])
        self.all_defl = np.array([])
        self.all_defl_shear = np.array([])

        offset = 0.0
        for e in self.data["elements"]:
            member_name = self.member_names.get(e["id"])
            n1 = self._node_by_id(e["start_node"])
            if not member_name or not n1:
                continue

            member = self.model.members[member_name]
            mL = member.L()
            pts = max(60, int(mL * 20))

            shear_data = member.shear_array('Fy', pts, 'Combo 1')
            moment_data = member.moment_array('Mz', pts, 'Combo 1')
            defl_data = member.deflection_array('dy', pts, 'Combo 1')

            local_x = shear_data[0]
            global_x = local_x + offset

            member._segment_member('Combo 1')
            thetas = np.zeros_like(local_x)
            for idx, xv in enumerate(local_x):
                for seg in member.SegmentsZ:
                    if seg.x1 <= xv <= seg.x2:
                        x_rel = min(xv - seg.x1, seg.x2 - seg.x1)
                        thetas[idx] = seg.slope(x_rel)
                        break

            if len(self.all_x) > 0 and len(global_x) > 0:
                mask = global_x > self.all_x[-1] + 1e-10
                self.all_x = np.concatenate([self.all_x, global_x[mask]])
                self.all_V = np.concatenate([self.all_V, shear_data[1][mask]])
                self.all_M = np.concatenate([self.all_M, moment_data[1][mask]])
                self.all_theta = np.concatenate([self.all_theta, thetas[mask]])
                self.all_defl = np.concatenate([self.all_defl, defl_data[1][mask]])
            else:
                self.all_x = global_x
                self.all_V = shear_data[1]
                self.all_M = moment_data[1]
                self.all_theta = thetas
                self.all_defl = defl_data[1]

            offset += mL

        kAG = self.k_shear * float(e["A"]) * (float(e["E"]) / (2 * (1 + 0.3)))
        if kAG > 0 and len(self.all_x) > 1:
            gamma = self.all_V / kAG
            dx_arr = np.diff(self.all_x)
            self.all_defl_shear = np.zeros_like(self.all_x)
            for i in range(len(dx_arr)):
                self.all_defl_shear[i + 1] = self.all_defl_shear[i] + (gamma[i] + gamma[i + 1]) / 2 * dx_arr[i]
        else:
            self.all_defl_shear = np.zeros_like(self.all_x)

    def vertex_id_flection(self, node_id):
        node = self.model.nodes[self._node_name(node_id)]
        return _combo_value(node.DY)

    def _plot_scale(self):
        xs = [float(n["x"]) for n in self.data["nodes"]]
        span = max(xs) - min(xs) if xs else 1.0
        return max(span * 0.075, 0.28)


def build_pynite_model(data):
    return PyNiteBeamModel(data)

# ──────────────────────────────────────────────────────────────
# 📊 Funciones de visualizacion con Plotly
# ──────────────────────────────────────────────────────────────
def plot_structure_plotly(data):
    fig = go.Figure()
    y_beam = 0
    y_scale = 0.075 * max([float(n["x"]) for n in data["nodes"]] + [1])

    for e in data["elements"]:
        n1 = next((n for n in data["nodes"] if n["id"] == e["start_node"]), None)
        n2 = next((n for n in data["nodes"] if n["id"] == e["end_node"]), None)
        if n1 and n2:
            fig.add_trace(go.Scatter(
                x=[float(n1["x"]), float(n2["x"])], y=[y_beam, y_beam],
                mode='lines', line=dict(color='#1e3a5f', width=8),
                name=f'E{e["id"]}', showlegend=False
            ))
            mid_x = (float(n1["x"]) + float(n2["x"])) / 2
            fig.add_annotation(x=mid_x, y=y_beam + y_scale * 0.12, text=f'E{e["id"]}',
                               showarrow=False, font=dict(size=8, color='#34495e'))

    for support in data["supports"]:
        node = next((n for n in data["nodes"] if n["id"] == support["node_id"]), None)
        if not node:
            continue
        x = float(node["x"])
        s = y_scale * 0.12
        if support["type"] == "Empotrado":
            fig.add_shape(type='rect', x0=x - 0.04 * y_scale, x1=x + 0.04 * y_scale,
                          y0=-s * 1.5, y1=s * 1.5,
                          fillcolor='#27ae60', line=dict(color='#1e8449', width=3))
            for i in range(5):
                yy = -s * 1.2 + i * s * 0.6
                fig.add_shape(type='line', x0=x - 0.03 * y_scale, x1=x + 0.03 * y_scale,
                              y0=yy, y1=yy + s * 0.3,
                              line=dict(color='#1e8449', width=1.5))
        elif support["type"] == "Articulado":
            fig.add_trace(go.Scatter(
                x=[x, x - 0.08 * y_scale, x + 0.08 * y_scale],
                y=[y_beam, y_beam - s * 1.8, y_beam - s * 1.8],
                mode='lines', fill='toself', fillcolor='#27ae60',
                line=dict(color='#1e8449', width=3), showlegend=False
            ))
            fig.add_shape(type='line', x0=x - 0.12 * y_scale, x1=x + 0.12 * y_scale,
                          y0=-s * 2.0, y1=-s * 2.0,
                          line=dict(color='#1e8449', width=3))
            for i in range(4):
                xx = x - 0.10 * y_scale + i * 0.06 * y_scale
                fig.add_shape(type='line', x0=xx, x1=xx - 0.02 * y_scale,
                              y0=-s * 2.0, y1=-s * 2.3,
                              line=dict(color='#1e8449', width=2))
        elif support["type"] == "Rodillo":
            fig.add_trace(go.Scatter(
                x=[x], y=[y_beam - s * 0.8],
                mode='markers', marker=dict(size=22, color='#27ae60', symbol='circle-open', line_width=3),
                showlegend=False
            ))
            fig.add_shape(type='line', x0=x - 0.12 * y_scale, x1=x + 0.12 * y_scale,
                          y0=-s * 1.4, y1=-s * 1.4,
                          line=dict(color='#1e8449', width=3))
            for i in range(4):
                xx = x - 0.10 * y_scale + i * 0.06 * y_scale
                fig.add_shape(type='line', x0=xx, x1=xx - 0.02 * y_scale,
                              y0=-s * 1.4, y1=-s * 1.7,
                              line=dict(color='#1e8449', width=2))

    for load in data["loads"]["point"]:
        node = next((n for n in data["nodes"] if n["id"] == load["node_id"]), None)
        if not node:
            continue
        x = float(node["x"])
        fy = float(load.get("fy", 0.0))
        if abs(fy) < 1e-9:
            continue
        direction = -1 if fy < 0 else 1
        y_tip = y_beam
        y_tail = y_beam + direction * abs(fy) * 0.008 * y_scale
        fig.add_annotation(
            x=x, y=y_tip, ax=x, ay=y_tail,
            xref='x', yref='y', axref='x', ayref='y',
            showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=2,
            arrowcolor='#e74c3c',
        )
        fig.add_annotation(x=x, y=y_tail + direction * 0.02 * y_scale,
                           text=f'{fy:.2f} kN', showarrow=False,
                           font=dict(size=9, color='#c0392b', weight='bold'))

    for load in data["loads"]["distributed"]:
        n1 = next((n for n in data["nodes"] if n["id"] == load["start_node"]), None)
        n2 = next((n for n in data["nodes"] if n["id"] == load["end_node"]), None)
        if not n1 or not n2:
            continue
        x1, x2 = sorted([float(n1["x"]), float(n2["x"])])
        w_start = float(load["w_start"])
        w_end = float(load["w_end"])
        avg_load = (w_start + w_end) / 2
        if abs(avg_load) < 1e-9:
            continue
        arrow_dir = -1 if avg_load < 0 else 1
        span = max([float(n["x"]) for n in data["nodes"]] + [1])
        load_height = span * 0.15

        y_w1 = y_beam + abs(w_start) / max(abs(w_start), abs(w_end), 1e-9) * load_height
        y_w2 = y_beam + abs(w_end) / max(abs(w_start), abs(w_end), 1e-9) * load_height

        fig.add_trace(go.Scatter(
            x=[x1, x2, x2, x1, x1], y=[y_beam, y_beam, y_w2, y_w1, y_beam],
            mode='lines', fill='toself', fillcolor='rgba(230,126,34,0.30)',
            line=dict(color='#e67e22', width=2.5), showlegend=False
        ))

        fig.add_trace(go.Scatter(
            x=[x1, x2], y=[y_w1, y_w2],
            mode='lines', line=dict(color='#e67e22', width=3),
            showlegend=False
        ))

        n_arrows = max(6, int((x2 - x1) * 3))
        xs = np.linspace(x1, x2, n_arrows)
        ws = np.linspace(w_start, w_end, n_arrows)

        for xi, wi in zip(xs, ws):
            if abs(wi) < 1e-9:
                continue
            yi = y_beam + abs(wi) / max(abs(w_start), abs(w_end), 1e-9) * load_height
            if arrow_dir < 0:
                fig.add_annotation(
                    x=xi, y=y_beam, ax=xi, ay=yi,
                    xref='x', yref='y', axref='x', ayref='y',
                    showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=1.5,
                    arrowcolor='#e67e22',
                )
            else:
                fig.add_annotation(
                    x=xi, y=yi, ax=xi, ay=y_beam,
                    xref='x', yref='y', axref='x', ayref='y',
                    showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=1.5,
                    arrowcolor='#e67e22',
                )

        mid_x = (x1 + x2) / 2
        mid_w = (w_start + w_end) / 2
        y_text = y_beam + load_height * 1.20 if arrow_dir > 0 else y_beam - load_height * 0.15
        fig.add_annotation(x=mid_x, y=y_text,
                           text=f'{mid_w:.2f} kN/m', showarrow=False,
                           font=dict(size=10, color='#d35400', weight='bold'))

    for node in data["nodes"]:
        fig.add_trace(go.Scatter(
            x=[float(node["x"])], y=[y_beam],
            mode='markers', marker=dict(size=10, color='#1e3a5f', line=dict(color='white', width=2)),
            showlegend=False
        ))
        fig.add_annotation(x=float(node["x"]), y=y_beam + y_scale * 0.22,
                           text=f'N{node["id"]}', showarrow=False,
                           font=dict(size=9, color='#1e3a5f', weight='bold'))

    xs = [float(n["x"]) for n in data["nodes"]]
    span = max(xs) - min(xs) if xs else 1.0
    load_h = span * 0.15
    fig.update_xaxes(title_text="X (m)", range=[min(xs) - span * 0.05, max(xs) + span * 0.05])
    fig.update_yaxes(scaleanchor="x", scaleratio=1, visible=False, range=[-y_scale * 0.5, load_h * 1.5])
    fig.update_layout(showlegend=False, margin=dict(l=40, r=20, t=30, b=40), height=320,
                      plot_bgcolor='white', paper_bgcolor='white')
    return fig


def plot_diagram_plotly(x, y, title, ylabel, color, unit="", y_range=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode='lines',
        line=dict(color=color, width=2.5),
        fill='tozeroy', fillcolor=color.replace(')', ',0.15)').replace('rgb', 'rgba'),
        name=title, showlegend=False,
        hovertemplate=f'x: %{{x:.3f}} m<br>{ylabel}: %{{y:.4f}} {unit}<extra></extra>'
    ))
    fig.add_trace(go.Scatter(
        x=x, y=np.zeros_like(x), mode='lines',
        line=dict(color='gray', width=0.8, dash='dot'),
        showlegend=False, hoverinfo='skip'
    ))

    if len(y) > 0 and np.max(np.abs(y)) > 1e-12:
        max_idx = np.argmax(np.abs(y))
        fig.add_annotation(
            x=x[max_idx], y=y[max_idx],
            text=f'{y[max_idx]:.3e} {unit}',
            showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.5,
            arrowcolor=color, font=dict(size=10, color=color),
            bgcolor='rgba(255,255,255,0.9)', bordercolor=color, borderwidth=1,
        )

    fig.update_xaxes(title_text="X (m)")
    fig.update_yaxes(title_text=f"{ylabel} ({unit})")
    if y_range is not None:
        fig.update_yaxes(range=y_range)
        
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, weight='bold')),
        margin=dict(l=60, r=20, t=40, b=40),
        height=300,
        hovermode='x unified',
        plot_bgcolor='white', paper_bgcolor='white',
    )
    return fig


def plot_reaction_plotly(ss):
    fig = go.Figure()
    y_beam = 0
    y_scale = ss._plot_scale()
    xs = [float(n["x"]) for n in ss.data["nodes"]]

    for e in ss.data["elements"]:
        n1 = ss._node_by_id(e["start_node"])
        n2 = ss._node_by_id(e["end_node"])
        if n1 and n2:
            fig.add_trace(go.Scatter(
                x=[float(n1["x"]), float(n2["x"])], y=[y_beam, y_beam],
                mode='lines', line=dict(color='#1e3a5f', width=8),
                showlegend=False
            ))

    for node in ss.data["nodes"]:
        fig.add_trace(go.Scatter(
            x=[float(node["x"])], y=[y_beam],
            mode='markers', marker=dict(size=10, color='#1e3a5f', line=dict(color='white', width=2)),
            showlegend=False
        ))
        fig.add_annotation(x=float(node["x"]), y=y_beam + y_scale * 0.22,
                           text=f'N{node["id"]}', showarrow=False,
                           font=dict(size=9, color='#1e3a5f', weight='bold'))

    for node_id, values in ss.reaction_force.items():
        node = ss._node_by_id(node_id)
        if not node:
            continue
        x = float(node["x"])

        fy = values.get("Fy", 0.0)
        if abs(fy) > 1e-9:
            direction = 1 if fy >= 0 else -1
            arrow_len = y_scale * 0.6
            y_tip = y_beam + direction * arrow_len
            fig.add_annotation(
                x=x, y=y_tip, ax=x, ay=y_beam,
                xref='x', yref='y', axref='x', ayref='y',
                showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=2.5,
                arrowcolor='#27ae60',
            )
            fig.add_annotation(x=x, y=y_tip + direction * y_scale * 0.12,
                               text=f'Fy = {fy:.2f} kN', showarrow=False,
                               font=dict(size=10, color='#1e8449', weight='bold'))

        mz = values.get("M", 0.0)
        if abs(mz) > 1e-9:
            fig.add_annotation(x=x, y=y_beam + y_scale * 0.55,
                               text=f'Mz = {mz:.2f} kN·m', showarrow=False,
                               font=dict(size=10, color='#8e44ad', weight='bold'))

        fx = values.get("Fx", 0.0)
        if abs(fx) > 1e-9:
            direction_x = 1 if fx >= 0 else -1
            fig.add_annotation(x=x + direction_x * y_scale * 0.15, y=y_beam,
                               text=f'Fx = {fx:.2f} kN', showarrow=False,
                               font=dict(size=9, color='#2980b9', weight='bold'))

    fig.update_xaxes(title_text="X (m)", range=[min(xs) - y_scale * 0.5, max(xs) + y_scale * 0.5])
    fig.update_yaxes(scaleanchor="x", scaleratio=1, visible=False,
                     range=[-y_scale * 1.2, y_scale * 0.8])
    fig.update_layout(showlegend=False, margin=dict(l=40, r=20, t=30, b=40), height=280,
                      plot_bgcolor='white', paper_bgcolor='white',
                      title=dict(text="Reacciones en Apoyos", font=dict(size=14, weight='bold')))
    return fig


# ──────────────────────────────────────────────────────────────
# 📋 Ejemplos predefinidos
# ──────────────────────────────────────────────────────────────
EXAMPLE_PROJECTS = {
    "Viga simplemente apoyada": {
        "nodes": [
            {"id": 1, "x": 0.0},
            {"id": 2, "x": 3.0},
            {"id": 3, "x": 6.0}
        ],
        "supports": [
            {"node_id": 1, "type": "Articulado"},
            {"node_id": 3, "type": "Articulado"}
        ],
        "loads": {
            "point": [{"node_id": 2, "fx": 0.0, "fy": -15.0, "mz": 0.0}],
            "distributed": []
        }
    },
    "Viga con voladizo": {
        "nodes": [
            {"id": 1, "x": 0.0},
            {"id": 2, "x": 4.0},
            {"id": 3, "x": 6.0}
        ],
        "supports": [
            {"node_id": 1, "type": "Empotrado"}
        ],
        "loads": {
            "point": [
                {"node_id": 2, "fx": 0.0, "fy": -10.0, "mz": 0.0},
                {"node_id": 3, "fx": 0.0, "fy": -8.0, "mz": 0.0}
            ],
            "distributed": []
        }
    },
    "Viga con carga distribuida": {
        "nodes": [
            {"id": 1, "x": 0.0},
            {"id": 2, "x": 2.5},
            {"id": 3, "x": 5.0}
        ],
        "supports": [
            {"node_id": 1, "type": "Articulado"},
            {"node_id": 3, "type": "Rodillo"}
        ],
        "loads": {
            "point": [],
            "distributed": [{"start_node": 1, "end_node": 3, "w_start": -5.0, "w_end": -5.0, "direction": "y"}]
        }
    },
    "Viga empotrada-empotrada": {
        "nodes": [
            {"id": 1, "x": 0.0},
            {"id": 2, "x": 4.0},
            {"id": 3, "x": 8.0}
        ],
        "supports": [
            {"node_id": 1, "type": "Empotrado"},
            {"node_id": 3, "type": "Empotrado"}
        ],
        "loads": {
            "point": [{"node_id": 2, "fx": 0.0, "fy": -20.0, "mz": 0.0}],
            "distributed": []
        }
    },
    "Viga continua 2 tramos": {
        "nodes": [
            {"id": 1, "x": 0.0},
            {"id": 2, "x": 5.0},
            {"id": 3, "x": 10.0}
        ],
        "supports": [
            {"node_id": 1, "type": "Articulado"},
            {"node_id": 2, "type": "Rodillo"},
            {"node_id": 3, "type": "Rodillo"}
        ],
        "loads": {
            "point": [],
            "distributed": [{"start_node": 1, "end_node": 3, "w_start": -8.0, "w_end": -8.0, "direction": "y"}]
        }
    }
}

def load_example(example_name):
    if example_name in EXAMPLE_PROJECTS:
        example_data = json.loads(json.dumps(EXAMPLE_PROJECTS[example_name]))
        nodes = sorted(example_data["nodes"], key=lambda n: n["x"])
        for i, node in enumerate(nodes):
            node["id"] = i + 1

        elements = []
        for i in range(len(nodes) - 1):
            elements.append({
                "id": i + 1,
                "start_node": nodes[i]["id"],
                "end_node": nodes[i + 1]["id"],
                "E": materials["E_default"],
                "A": materials["A_default"],
                "I": materials["I_default"]
            })

        st.session_state.beam_data["beam"] = {
            "nodes": nodes,
            "elements": elements,
            "supports": example_data["supports"],
            "loads": example_data["loads"]
        }
        st.session_state.solved_model = None
        save_to_history()
        st.success(f"✅ Ejemplo '{example_name}' cargado")

# ════════════════════════════════════════════════════════════════
# 🛠️ BARRA LATERAL
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🧰 Panel de Herramientas")

    sections = {
        "📍 Nodos": "nodes",
        "🧱 Apoyos": "supports",
        "⬇️ Cargas": "loads",
        "⚙️ Materiales": "materials",
        "📂 Proyecto": "project"
    }

    selected_section = st.radio(
        "Seccion",
        list(sections.keys()),
        label_visibility="collapsed"
    )

    st.divider()

    # ────────────────────────────────────────────────────────────
    # 📍 SECCION: NODOS
    # ────────────────────────────────────────────────────────────
    if selected_section == "📍 Nodos":
        st.markdown("### 📍 Gestion de Nodos")

        with st.container():
            col1, col2 = st.columns([3, 1])
            x = col1.number_input(
                "Coordenada X (m)",
                value=0.0,
                step=0.5,
                format="%.2f",
                key="new_node_x",
                label_visibility="collapsed"
            )
            if col2.button("➕", use_container_width=True, help="Añadir nodo"):
                add_node(x)
                st.rerun()

        st.divider()

        st.markdown("**Nodos definidos:**")

        if not data["nodes"]:
            st.info("No hay nodos. Añada nodos para comenzar.")
        else:
            node_data = []
            for n in sorted(data["nodes"], key=lambda x: x["id"]):
                has_support = any(s["node_id"] == n["id"] for s in data["supports"])
                has_load = any(l["node_id"] == n["id"] for l in data["loads"]["point"])
                status = []
                if has_support:
                    status.append("🔗 Apoyo")
                if has_load:
                    status.append("⚡ Carga")
                node_data.append({
                    "ID": f"N{n['id']}",
                    "X (m)": n["x"],
                    "Estado": ", ".join(status) if status else "—"
                })

            df_nodes = pd.DataFrame(node_data)
            st.dataframe(df_nodes, use_container_width=True, hide_index=True)

            st.markdown("**Eliminar nodo:**")
            nodes_to_delete = st.multiselect(
                "Seleccione nodos a eliminar",
                options=[n["id"] for n in data["nodes"]],
                format_func=lambda x: f"N{x}",
                label_visibility="collapsed"
            )
            if nodes_to_delete and st.button("🗑️ Eliminar seleccionados", type="primary"):
                for nid in nodes_to_delete:
                    remove_node(nid)
                st.rerun()

    # ────────────────────────────────────────────────────────────
    # 🧱 SECCION: APOYOS
    # ────────────────────────────────────────────────────────────
    elif selected_section == "🧱 Apoyos":
        st.markdown("### 🧱 Asignar Apoyos")

        node_ids = [n["id"] for n in sorted(data["nodes"], key=lambda x: x["id"])]

        if not node_ids:
            st.warning("⚠️ Añada nodos primero en la seccion Nodos.")
        else:
            col1, col2 = st.columns(2)
            s_node = col1.selectbox("Nodo", node_ids, format_func=lambda x: f"N{x}")
            s_type = col2.selectbox("Tipo", ["Empotrado", "Articulado", "Rodillo"])

            type_icons = {"Empotrado": "🔒", "Articulado": "🔺", "Rodillo": "⚙️"}

            if st.button(f"{type_icons[s_type]} Asignar Apoyo", use_container_width=True):
                if add_support(s_node, s_type):
                    st.success(f"Apoyo {s_type} asignado a N{s_node}")
                    st.rerun()
                else:
                    st.error("Este nodo ya tiene un apoyo asignado")

        st.divider()

        st.markdown("**Condiciones de Frontera:**")

        if not data["supports"]:
            st.info("No hay apoyos definidos.")
        else:
            support_data = []
            for s in sorted(data["supports"], key=lambda x: x["node_id"]):
                support_data.append({
                    "Nodo": f"N{s['node_id']}",
                    "Tipo": s["type"],
                    "Restricciones": {
                        "Empotrado": "Dx, Dy, Rz",
                        "Articulado": "Dx, Dy",
                        "Rodillo": "Dy"
                    }.get(s["type"], "—")
                })

            df_supports = pd.DataFrame(support_data)
            st.dataframe(df_supports, use_container_width=True, hide_index=True)

            st.markdown("""
            **Leyenda:**
            - 🔒 Empotrado: Fija traslacion y rotacion
            - 🔺 Articulado: Fija ambas translaciones
            - ⚙️ Rodillo: Fija una traslacion (vertical)
            """)

            support_to_delete = st.selectbox(
                "Eliminar apoyo",
                options=[s["node_id"] for s in data["supports"]],
                format_func=lambda x: f"N{x}",
                key="del_support_select"
            )
            if st.button("🗑️ Eliminar apoyo", type="primary"):
                remove_support(support_to_delete)
                st.rerun()

    # ────────────────────────────────────────────────────────────
    # ⬇️ SECCION: CARGAS
    # ────────────────────────────────────────────────────────────
    elif selected_section == "⬇️ Cargas":
        st.markdown("### ⬇️ Aplicar Cargas")

        node_ids = [n["id"] for n in sorted(data["nodes"], key=lambda x: x["id"])]

        if not node_ids:
            st.warning("⚠️ Añada nodos primero.")
        else:
            load_type = st.radio(
                "Tipo de carga",
                ["Puntual", "Distribuida"],
                horizontal=True
            )

            if load_type == "Puntual":
                with st.container():
                    col1, col2 = st.columns(2)
                    p_node = col1.selectbox("Nodo", node_ids, format_func=lambda x: f"N{x}")
                    fy = col2.number_input("Fy (kN)", value=-10.0, step=1.0)

                col_info = st.columns([1, 3])
                with col_info[0]:
                    st.markdown("**Signo:**")
                with col_info[1]:
                    st.markdown("⬆️ Positivo = Hacia arriba<br>⬇️ Negativo = Hacia abajo", unsafe_allow_html=True)

                if st.button("⚡ Aplicar Carga Puntual", use_container_width=True):
                    add_point_load(p_node, fy)
                    st.success(f"Carga puntual de {fy} kN aplicada en N{p_node}")
                    st.rerun()

            else:
                if len(node_ids) < 2:
                    st.warning("Se necesitan al menos 2 nodos para carga distribuida.")
                else:
                    col1, col2 = st.columns(2)
                    n1 = col1.selectbox("Nodo Inicio", node_ids, format_func=lambda x: f"N{x}")
                    n2 = col2.selectbox("Nodo Fin", node_ids, format_func=lambda x: f"N{x}")

                    col3, col4 = st.columns(2)
                    w1 = col3.number_input("q inicio (kN/m)", value=-5.0, step=0.5)
                    w2 = col4.number_input("q fin (kN/m)", value=-5.0, step=0.5)

                    if st.button("📊 Aplicar Carga Distribuida", use_container_width=True):
                        if n1 != n2:
                            start, end = (n1, n2) if n1 < n2 else (n2, n1)
                            add_distributed_load(start, end, w1, w2)
                            st.success(f"Carga distribuida de {w1} a {w2} kN/m aplicada")
                            st.rerun()
                        else:
                            st.error("Seleccione nodos diferentes")

        st.divider()

        st.markdown("**Cargas Definidas:**")

        total_point = len(data["loads"]["point"])
        total_dist = len(data["loads"]["distributed"])

        col_p, col_d = st.columns(2)
        col_p.metric("Puntuales", total_point)
        col_d.metric("Distribuidas", total_dist)

        if total_point > 0:
            st.markdown("**Cargas Puntuales:**")
            for i, l in enumerate(data["loads"]["point"]):
                col1, col2 = st.columns([4, 1])
                col1.markdown(f"• **N{l['node_id']}**: {l['fy']} kN ⬇️" if l['fy'] < 0 else f"• **N{l['node_id']}**: {l['fy']} kN ⬆️")
                if col2.button("🗑️", key=f"del_pt_{i}"):
                    remove_point_load(i)
                    st.rerun()

        if total_dist > 0:
            st.markdown("**Cargas Distribuidas:**")
            for i, l in enumerate(data["loads"]["distributed"]):
                col1, col2 = st.columns([4, 1])
                col1.markdown(f"• **N{l['start_node']} → N{l['end_node']}**: {l['w_start']} a {l['w_end']} kN/m")
                if col2.button("🗑️", key=f"del_dist_{i}"):
                    remove_distributed_load(i)
                    st.rerun()

        if total_point == 0 and total_dist == 0:
            st.info("No hay cargas definidas.")

    # ────────────────────────────────────────────────────────────
    # ⚙️ SECCION: MATERIALES
    # ────────────────────────────────────────────────────────────
    elif selected_section == "⚙️ Materiales":
        st.markdown("### ⚙️ Propiedades de Materiales")

        st.info("Configuracion de propiedades por defecto para nuevos elementos")

        col1, col2 = st.columns(2)
        with col1:
            E = st.number_input(
                "Modulo E (kN/m²)",
                value=float(materials["E_default"]) / 1000,
                step=1000.0,
                format="%.0f",
                help="Modulo de elasticidad"
            )
            materials["E_default"] = E * 1000

        with col2:
            A = st.number_input(
                "Area A (m²)",
                value=materials["A_default"],
                step=0.001,
                format="%.5f",
                help="Area de la seccion transversal"
            )
            materials["A_default"] = A

        I = st.number_input(
            "Inercia I (m⁴)",
            value=materials["I_default"],
            step=0.00001,
            format="%.6f",
            help="Momento de inercia"
        )
        materials["I_default"] = I

        k_shear = st.number_input(
            "Factor de forma por cortante k",
            value=materials.get("k_shear", 1.0),
            min_value=0.1, max_value=5.0, step=0.1,
            help="Rectangular: 1.5, Circular: 1.11, I/W: ~1.0"
        )
        materials["k_shear"] = k_shear

        st.divider()

        st.markdown("**Secciones comunes:**")
        sections_presets = {
            "HEB 200": {"A": 0.0078, "I": 0.0000567},
            "HEA 200": {"A": 0.0069, "I": 0.0000369},
            "IPE 200": {"A": 0.00228, "I": 0.00001944},
            "Viga rectangular 30x50 cm": {"A": 0.15, "I": 0.0003125},
        }

        for name, vals in sections_presets.items():
            if st.button(f"Aplicar {name}"):
                materials["A_default"] = vals["A"]
                materials["I_default"] = vals["I"]
                st.success(f"Seccion {name} aplicada")
                st.rerun()

    # ────────────────────────────────────────────────────────────
    # 📂 SECCION: PROYECTO
    # ────────────────────────────────────────────────────────────
    elif selected_section == "📂 Proyecto":
        st.markdown("### 📂 Gestion de Proyecto")

        project_name = st.text_input(
            "Nombre del proyecto",
            value=st.session_state.beam_data.get("name", "Nuevo Proyecto")
        )
        st.session_state.beam_data["name"] = project_name

        st.divider()

        st.markdown("**Acciones rapidas:**")

        col_undo, col_redo = st.columns(2)
        with col_undo:
            can_undo = st.session_state.history_index > 0
            st.button("↩️ Deshacer", disabled=not can_undo, use_container_width=True, on_click=undo)
        with col_redo:
            can_redo = st.session_state.history_index < len(st.session_state.history) - 1
            st.button("↪️ Rehacer", disabled=not can_redo, use_container_width=True, on_click=redo)

        if st.button("🧨 Borrar Todo", type="primary", use_container_width=True):
            st.session_state.beam_data["beam"] = {
                "nodes": [],
                "elements": [],
                "supports": [],
                "loads": {"point": [], "distributed": []}
            }
            st.session_state.solved_model = None
            save_to_history()
            st.rerun()

        st.divider()

        st.markdown("**Guardar/Cargar:**")

        json_str = json.dumps(st.session_state.beam_data, indent=2)
        st.download_button(
            "💾 Descargar Modelo (JSON)",
            json_str,
            file_name=f"modelo_{project_name.replace(' ', '_')}.json",
            mime="application/json",
            use_container_width=True
        )

        uploaded_file = st.file_uploader(
            "📤 Cargar Modelo (JSON)",
            type=["json"],
            help="Seleccione un archivo JSON previamente guardado"
        )

        if uploaded_file:
            try:
                loaded_data = json.load(uploaded_file)
                if "beam" in loaded_data and "nodes" in loaded_data["beam"]:
                    if st.button("✅ Confirmar carga"):
                        st.session_state.beam_data = loaded_data
                        st.session_state.solved_model = None
                        save_to_history()
                        st.success("Modelo cargado correctamente")
                        st.rerun()
            except Exception as e:
                st.error(f"Error al cargar: {e}")

        st.divider()

        st.markdown("**📚 Ejemplos Predefinidos:**")

        for name in EXAMPLE_PROJECTS.keys():
            if st.button(f"📐 {name}", use_container_width=True):
                load_example(name)
                st.rerun()

# ════════════════════════════════════════════════════════════════
# 🖥️ AREA PRINCIPAL
# ════════════════════════════════════════════════════════════════
st.markdown("# Academic Mechanics of Materials")
st.markdown(f"**Proyecto:** {st.session_state.beam_data.get('name', 'Sin nombre')} | **Version:** {st.session_state.beam_data['version']}")

top_col1, top_col2 = st.columns([1, 4])

with top_col1:
    solve_btn = st.button("▶️ Resolver Modelo", type="primary", use_container_width=True)

if solve_btn:
    if not data["nodes"]:
        st.error("⚠️ Defina al menos un nodo para resolver.")
    elif not data["supports"]:
        st.error("⚠️ Defina al menos un apoyo para resolver.")
    elif len(data["nodes"]) < 2:
        st.error("⚠️ Se necesitan al menos 2 nodos para formar un elemento.")
    else:
        with st.spinner("🔄 Calculando... por favor espere"):
            try:
                ss = build_pynite_model(data)
                ss.solve(k_shear=materials.get("k_shear", 1.0))
                st.session_state.solved_model = ss
                st.success("✅ Modelo resuelto correctamente")

            except Exception as e:
                st.error(f"❌ Error en el calculo: {str(e)}")
                import traceback
                with st.expander("Detalles del error"):
                    st.code(traceback.format_exc())
                st.session_state.solved_model = None

st.divider()

tab_struct, tab_reactions, tab_diagrams, tab_data = st.tabs([
    "🏗️ Estructura",
    "🔄 Reacciones",
    "📈 Diagramas",
    "📋 Datos Numericos"
])

# ─── 1. Vista de Estructura ───
with tab_struct:
    if data["nodes"]:
        try:
            fig_preview = plot_structure_plotly(data)
            st.plotly_chart(fig_preview, use_container_width=True)
        except Exception as e:
            st.error(f"Error al dibujar la estructura: {e}")
    else:
        st.info("👈 Utilice el panel lateral para añadir nodos, apoyos y cargas.")

# ─── 2. Reacciones ───
with tab_reactions:
    ss = st.session_state.solved_model
    if not ss:
        st.info("⬆️ Presione **Resolver Modelo** para ver las reacciones.")
    else:
        fig = plot_reaction_plotly(ss)
        st.plotly_chart(fig, use_container_width=True, key="fig_reactions_main")

        st.divider()
        st.markdown("### 🔄 Reacciones en Apoyos")
        try:
            reactions = ss.reaction_force
            if reactions:
                reaction_data = []
                for node_id, values in sorted(reactions.items()):
                    if isinstance(values, dict):
                        reaction_data.append({
                            "Nodo": f"N{node_id}",
                            "Fx (kN)": round(values.get('Fx', 0), 4),
                            "Fy (kN)": round(values.get('Fy', 0), 4),
                            "Mz (kN·m)": round(values.get('M', 0), 4)
                        })
                df_reactions = pd.DataFrame(reaction_data)
                st.dataframe(df_reactions, use_container_width=True, hide_index=True)
            else:
                st.info("No se encontraron reacciones")
        except Exception as e:
            st.error(f"Error al obtener reacciones: {e}")

# ─── 3. Diagramas de Resultados ───
with tab_diagrams:
    ss = st.session_state.solved_model

    if not ss:
        st.info("⬆️ Presione **Resolver Modelo** para generar los diagramas de resultados.")
    else:
        st.markdown("###  Diagramas de Resultados")

        col_ei1, col_ei2 = st.columns([1, 3])
        with col_ei1:
            ei_mode = st.radio(
                "Modo de rigidez",
                ["EI = 1 (adimensional)", "Material seleccionado"],
                index=1,
                horizontal=False,
                label_visibility="collapsed"
            )

        use_ei1 = ei_mode == "EI = 1 (adimensional)"
        ei_real = materials["E_default"] * materials["I_default"]

        if use_ei1:
            st.info(f"📐 Modo adimensional | EI real = {ei_real:,.2f} kN·m² | Se muestra EI·θ y EI·δ")

        st.divider()

        col_ck1, col_ck2, col_ck3, col_ck4, col_ck5, col_ck6 = st.columns(6)
        show_shear = col_ck1.checkbox("Cortante (V)", value=True)
        show_defl_v = col_ck2.checkbox("Defl. Cortante (δ_V)", value=True)
        show_moment = col_ck3.checkbox("Momento (M)", value=True)
        show_defl_m = col_ck4.checkbox("Defl. Momento (δ_M)", value=True)
        show_theta = col_ck5.checkbox("Giro (θ)", value=True)
        show_total = col_ck6.checkbox("Defl. Total", value=True)

        st.divider()

        # Calcular escala compartida para deformaciones
        if use_ei1:
            y_defl_m = ss.all_defl * ei_real
            y_defl_v = ss.all_defl_shear * ei_real
            y_total = y_defl_m + y_defl_v
        else:
            y_defl_m = ss.all_defl
            y_defl_v = ss.all_defl_shear
            y_total = y_defl_m + y_defl_v
            
        max_defl = max(np.max(np.abs(y_defl_m)), np.max(np.abs(y_defl_v)), np.max(np.abs(y_total)))
        shared_y_range = [-max_defl * 1.1, max_defl * 1.1] if max_defl > 0 else None

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Cortante")
            if show_shear:
                fig = plot_diagram_plotly(ss.all_x, ss.all_V, "Fuerza Cortante", "V", "#e74c3c", "kN")
                st.plotly_chart(fig, use_container_width=True, key="fig_shear")

            if show_defl_v:
                if use_ei1:
                    title_v = "Deformacion por Cortante (EI·δ_V)"
                    ylabel_v = "EI·δ_V"
                    unit_v = "kN·m³"
                else:
                    title_v = "Deformacion por Cortante"
                    ylabel_v = "δ_V"
                    unit_v = "m"
                fig = plot_diagram_plotly(ss.all_x, y_defl_v, title_v, ylabel_v, "#f39c12", unit_v, y_range=shared_y_range)
                st.plotly_chart(fig, use_container_width=True, key="fig_defl_v")

        with col2:
            st.markdown("#### Momento Flector")
            if show_moment:
                fig = plot_diagram_plotly(ss.all_x, ss.all_M, "Momento Flector", "M", "#3498db", "kN·m")
                st.plotly_chart(fig, use_container_width=True, key="fig_moment")

            if show_defl_m:
                if use_ei1:
                    title_m = "Deformacion por Momento (EI·δ_M)"
                    ylabel_m = "EI·δ_M"
                    unit_m = "kN·m³"
                else:
                    title_m = "Deformacion por Momento (Flexion)"
                    ylabel_m = "δ_M"
                    unit_m = "m"
                fig = plot_diagram_plotly(ss.all_x, y_defl_m, title_m, ylabel_m, "#2ecc71", unit_m, y_range=shared_y_range)
                st.plotly_chart(fig, use_container_width=True, key="fig_defl_m")

        with col3:
            st.markdown("#### Giro y Deformacion Total")
            if show_theta:
                if use_ei1:
                    y_vals = ss.all_theta * ei_real
                    title = "Giro (EI·θ)"
                    ylabel = "EI·θ"
                    unit = "kN·m²·rad"
                else:
                    y_vals = ss.all_theta
                    title = "Giro (Rotacion)"
                    ylabel = "θ"
                    unit = "rad"
                fig = plot_diagram_plotly(ss.all_x, y_vals, title, ylabel, "#9b59b6", unit)
                st.plotly_chart(fig, use_container_width=True, key="fig_theta")

            if show_total:
                if use_ei1:
                    title_t = "Deformacion Total (EI·δ)"
                    ylabel_t = "EI·δ_total"
                    unit_t = "kN·m³"
                else:
                    title_t = "Deformacion Total"
                    ylabel_t = "δ_total"
                    unit_t = "m"
                fig = plot_diagram_plotly(ss.all_x, y_total, title_t, ylabel_t, "#1abc9c", unit_t, y_range=shared_y_range)
                st.plotly_chart(fig, use_container_width=True, key="fig_total")

# ─── 4. Datos Numericos ───
with tab_data:
    ss = st.session_state.solved_model

    if not ss:
        st.info("⬆️ Resuelva el modelo primero para ver los datos numericos.")
    else:
        st.markdown("### 📋 Resultados Detallados")

        with st.expander("📐 Informacion del Modelo", expanded=True):
            info_col1, info_col2, info_col3 = st.columns(3)
            info_col1.metric("Nodos", len(data["nodes"]))
            info_col2.metric("Elementos", len(data["elements"]))
            info_col3.metric("Apoyos", len(data["supports"]))

            st.markdown("**Propiedades de Material:**")
            mat_col1, mat_col2, mat_col3, mat_col4 = st.columns(4)
            mat_col1.metric("E", f"{materials['E_default']/1000:.0f} MN/m²")
            mat_col2.metric("A", f"{materials['A_default']*10000:.2f} cm²")
            mat_col3.metric("I", f"{materials['I_default']*1e8:.2f} cm⁴")
            mat_col4.metric("k", f"{materials.get('k_shear', 1.0):.1f}")

        st.markdown("### ↕️ Desplazamientos en Nodos")
        try:
            node_deflections = []
            for node in data["nodes"]:
                try:
                    deflection = ss.vertex_id_flection(node["id"])
                    node_deflections.append({
                        "Nodo": f"N{node['id']}",
                        "X (m)": node["x"],
                        "Deflexion (m)": round(deflection, 6)
                    })
                except:
                    node_deflections.append({
                        "Nodo": f"N{node['id']}",
                        "X (m)": node["x"],
                        "Deflexion (m)": 0.0
                    })

            df_deflections = pd.DataFrame(node_deflections)
            st.dataframe(df_deflections, use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"No se pudieron obtener todos los desplazamientos: {e}")

        st.markdown("### 📊 Valores Maximos")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("V max", f"{np.max(np.abs(ss.all_V)):.3f} kN")
        c2.metric("M max", f"{np.max(np.abs(ss.all_M)):.3f} kN·m")
        c3.metric("θ max", f"{np.max(np.abs(ss.all_theta)):.6f} rad")
        c4.metric("δ_M max", f"{np.max(np.abs(ss.all_defl))*1000:.4f} mm")
        c5.metric("δ_V max", f"{np.max(np.abs(ss.all_defl_shear))*1000:.4f} mm")
        total_defl = ss.all_defl + ss.all_defl_shear
        c6.metric("δ_total max", f"{np.max(np.abs(total_defl))*1000:.4f} mm")

        st.markdown("### 📤 Exportar Datos")
        if st.button("📊 Exportar resultados a CSV", use_container_width=True):
            try:
                all_data = []

                reactions = ss.reaction_force
                for node_id, values in sorted(reactions.items()):
                    if isinstance(values, dict):
                        all_data.append({
                            "Tipo": "Reaccion",
                            "Nodo": f"N{node_id}",
                            "Fx_kN": values.get('Fx', 0),
                            "Fy_kN": values.get('Fy', 0),
                            "Mz_kNm": values.get('M', 0)
                        })

                for nd in node_deflections:
                    all_data.append({
                        "Tipo": "Desplazamiento",
                        "Nodo": nd["Nodo"],
                        "Fx_kN": "",
                        "Fy_kN": nd["Deflexion (m)"],
                        "Mz_kNm": ""
                    })

                if all_data:
                    df_export = pd.DataFrame(all_data)
                    csv = df_export.to_csv(index=False)
                    st.download_button(
                        "Descargar CSV",
                        csv,
                        file_name=f"resultados_{st.session_state.beam_data.get('name', 'modelo').replace(' ', '_')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                else:
                    st.warning("No hay datos para exportar")
            except Exception as e:
                st.error(f"Error al exportar: {e}")

# ─── Footer ───
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: #888; padding: 10px;'>
    Academic Mechanics of Materials | Desarrollado con Streamlit y PyNite<br>
    <small>Herramienta educativa para analisis de estructuras isostaticas e hiperestaticas</small>
    </div>
    """,
    unsafe_allow_html=True
)
