import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output

# ===============================
# LOAD DATA
# ===============================
df = pd.read_csv("ansys_data.csv")

# ===============================
# CONSTANTS
# ===============================
LAMBDA = 12.05
DEFORMATION_LIMIT_MM = 2.5
STRESS_LIMIT_MPA = 250

# ===============================
# DERIVED VALUES
# ===============================
df["Deformation_mm"] = df["Total Deformation (m)"] * LAMBDA * 1000
df["Stress_MPa"] = df["Equivalent (von-Mises) Stress (Pa)"] * LAMBDA / 1e6

# ===============================
# DAMAGE INDICES
# ===============================
df["D_delta"] = (df["Deformation_mm"] / DEFORMATION_LIMIT_MM).clip(0,1)
df["D_sigma"] = (df["Stress_MPa"] / STRESS_LIMIT_MPA).clip(0,1)
df["D_CI"] = df["CrackIndex"].clip(0,1)
df["D_SR"] = (1 - df["Stiffness Reduction Factor"]).clip(0,1)
df["D_R"] = df["ReliefIndex_thr"].clip(0,1)

df["OHI"] = (
    0.30*df["D_sigma"] +
    0.25*df["D_delta"] +
    0.25*df["D_CI"] +
    0.15*df["D_SR"] +
    0.05*df["D_R"]
).clip(0,1)

GLOBAL_OHI = df["OHI"].mean()

# SIGNAL FEATURES
I = df["I"].values
Q = df["Q"].values

# ===============================
# GLOBAL COLOR SCALE
# ===============================
CUSTOM_SCALE = [
    [0.0, "green"],
    [0.33, "yellow"],
    [0.66, "orange"],
    [1.0, "red"]
]

# ===============================
# DASH APP
# ===============================
app = Dash(__name__)
app.title = "ANSYS Digital Twin Dashboard"

# ===============================
# LAYOUT
# ===============================
app.layout = html.Div(style={"backgroundColor":"#f9f9f9","padding":"10px"}, children=[

    html.H2("ANSYS Digital Twin Dashboard", style={"textAlign":"center"}),

    dcc.Dropdown(
        id="index-choice",
        options=[
            {"label":"Crack Index","value":"CrackIndex"},
            {"label":"Stiffness Reduction","value":"Stiffness Reduction Factor"},
            {"label":"Corrosion Likelihood","value":"CorrosionLikelihood"},
            {"label":"Deformation","value":"Deformation_mm"},
            {"label":"Stress","value":"Stress_MPa"},
            {"label":"IQ Signal","value":"Signal"},
            {"label":"Relief Index","value":"ReliefIndex_thr"},
            {"label":"Overall Health Index","value":"OHI"},
        ],
        value="OHI",
        clearable=False,
        style={"width":"50%","margin":"auto"}
    ),

    dcc.Graph(id="model-3d", style={"height":"75vh"}),

    html.Div(dcc.Graph(id="ohi-gauge"), id="gauge-box"),
    html.Div(dcc.Graph(id="g1"), id="box1"),
    html.Div(dcc.Graph(id="g2"), id="box2"),
    html.Div(dcc.Graph(id="g3"), id="box3"),
])

# ===============================
# VISIBILITY CONTROL
# ===============================
@app.callback(
    Output("gauge-box","style"),
    Output("box1","style"),
    Output("box2","style"),
    Output("box3","style"),
    Input("index-choice","value")
)
def toggle_visibility(index):
    show={"display":"block"}
    hide={"display":"none"}

    if index=="OHI":
        return show,show,hide,hide
    if index=="CrackIndex":
        return hide,show,show,hide
    if index=="Stiffness Reduction Factor":
        return hide,show,show,hide
    if index=="CorrosionLikelihood":
        return hide,show,hide,hide
    if index=="Deformation_mm" or index=="Stress_MPa":
        return hide,show,hide,hide
    if index=="ReliefIndex_thr":
        return hide,show,show,show
    if index=="Signal":
        return hide,show,show,show
    return hide,hide,hide,hide

# ===============================
# HELPER FUNCTION
# ===============================
def line(x,y,title,xlabel,ylabel,hl=None):
    fig=go.Figure(go.Scatter(x=x,y=y,mode="lines"))
    fig.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel)
    if hl is not None:
        fig.add_hline(y=hl,line_dash="dash",line_color="red")
    return fig

# ===============================
# CALLBACK
# ===============================
@app.callback(
    Output("model-3d","figure"),
    Output("ohi-gauge","figure"),
    Output("g1","figure"),
    Output("g2","figure"),
    Output("g3","figure"),
    Input("index-choice","value")
)
def update_figures(index):

    empty=go.Figure()

    color_map={
        "CrackIndex": df["CrackIndex"],
        "Stiffness Reduction Factor": 1-df["Stiffness Reduction Factor"],
        "CorrosionLikelihood": df["CorrosionLikelihood"],
        "Deformation_mm": (df["Deformation_mm"]/DEFORMATION_LIMIT_MM).clip(0,1),
        "Stress_MPa": (df["Stress_MPa"]/STRESS_LIMIT_MPA).clip(0,1),
        "ReliefIndex_thr": df["ReliefIndex_thr"],
        "OHI": df["OHI"],
        "Signal": (np.sqrt(I**2+Q**2)/np.max(np.sqrt(I**2+Q**2))).clip(0,1)
    }

    fig3d=go.Figure(go.Scatter3d(
        x=df["X"],y=df["Y"],z=df["Z"],
        mode="markers",
        marker=dict(
            size=4,
            color=color_map[index],
            colorscale=CUSTOM_SCALE,
            cmin=0,
            cmax=1,
            showscale=True,
            colorbar=dict(
                title="Severity (0–1)",
                thickness=20,
                len=0.8,
                x=1.05,
                tickvals=[0,0.25,0.5,0.75,1],
                ticktext=["0","0.25","0.5","0.75","1"]
            )
        ),
        customdata=df[["NodeNumber","X","Y","Z","CrackIndex",
                       "Stiffness Reduction Factor","I","Q",
                       "Deformation_mm","Stress_MPa",
                       "ReliefIndex_thr","CorrosionLikelihood","OHI"]],
        hovertemplate=
        "Node: %{customdata[0]}<br>"
        "X,Y,Z: (%{customdata[1]:.3f}, %{customdata[2]:.3f}, %{customdata[3]:.3f})<br>"
        "CI: %{customdata[4]:.3f}<br>"
        "Stiff: %{customdata[5]:.3f}<br>"
        "I: %{customdata[6]:.3f}<br>"
        "Q: %{customdata[7]:.3f}<br>"
        "Def: %{customdata[8]:.3f} mm<br>"
        "Stress: %{customdata[9]:.1f} MPa<br>"
        "Relief: %{customdata[10]:.3f}<br>"
        "Corrosion: %{customdata[11]:.3f}<br>"
        "OHI: %{customdata[12]:.3f}"
    ))

    fig3d.update_layout(
        title="3D Model",
        scene=dict(xaxis_title="X",yaxis_title="Y",zaxis_title="Z")
    )

    gauge=go.Figure(go.Indicator(
        mode="gauge+number",
        value=GLOBAL_OHI,
        title={"text":"Overall Health Index"},
        gauge={"axis":{"range":[0,1]}}
    ))

    if index=="CrackIndex":
        return fig3d,empty,\
               line(df["NodeNumber"],df["CrackIndex"],
                    "Crack Index vs Node","Node","Crack Index"),\
               line(df["CrackIndex"],df["Stiffness Reduction Factor"],
                    "Crack Index vs Stiffness","Crack Index","Stiffness"),\
               empty

    if index=="Stiffness Reduction Factor":
        return fig3d,empty,\
               line(df["NodeNumber"],df["Stiffness Reduction Factor"],
                    "Stiffness vs Node","Node","Stiffness"),\
               line(df["CrackIndex"],df["Stiffness Reduction Factor"],
                    "Stiffness vs Crack Index","Crack Index","Stiffness"),\
               empty

    if index=="CorrosionLikelihood":
        return fig3d,empty,\
               line(df["NodeNumber"],df["CorrosionLikelihood"],
                    "Corrosion Likelihood vs Node",
                    "Node","Corrosion Likelihood"),\
               empty,empty

    if index=="Deformation_mm":
        return fig3d,empty,\
               line(df["NodeNumber"],df["Deformation_mm"],
                    "Deformation vs Node","Node",
                    "Deformation (mm)",DEFORMATION_LIMIT_MM),\
               empty,empty

    if index=="Stress_MPa":
        return fig3d,empty,\
               line(df["NodeNumber"],df["Stress_MPa"],
                    "Stress vs Node","Node",
                    "Stress (MPa)",STRESS_LIMIT_MPA),\
               empty,empty

    if index=="ReliefIndex_thr":
        return fig3d,empty,\
               line(df["NodeNumber"],df["ReliefIndex_thr"],
                    "Relief vs Node","Node","Relief Index"),\
               go.Figure(go.Histogram(x=df["ReliefIndex_raw"])).update_layout(
                    title="Relief Raw Distribution",
                    xaxis_title="Relief Raw",
                    yaxis_title="Frequency"),\
               go.Figure(go.Mesh3d(
                    x=df["X"],y=df["Y"],z=df["ReliefIndex_thr"],
                    intensity=df["ReliefIndex_thr"],
                    colorscale=CUSTOM_SCALE,
                    opacity=0.8,
                    showscale=False)).update_layout(
                    title="3D Relief Surface",
                    scene=dict(xaxis_title="X",
                               yaxis_title="Y",
                               zaxis_title="Relief"))

    if index=="Signal":
        return fig3d,empty,\
               line(df["NodeNumber"],df["I"],
                    "I vs Node","Node","In-phase (I)"),\
               line(df["NodeNumber"],df["Q"],
                    "Q vs Node","Node","Quadrature (Q)"),\
               go.Figure(go.Scatter(
                    x=I,y=Q,mode="markers")).update_layout(
                    title="IQ Constellation Diagram",
                    xaxis_title="I",yaxis_title="Q")

    if index=="OHI":
        return fig3d,gauge,\
               line(df["NodeNumber"],df["OHI"],
                    "OHI vs Node","Node","OHI"),\
               empty,empty

    return fig3d,empty,empty,empty,empty

# ===============================
# RUN
# ===============================
if __name__=="__main__":
    app.run(debug=True)