#!/usr/bin/env python3
"""Reconstruct Figures 1–22 of the supplied AOA model reduction manuscript.

Install: python -m pip install numpy scipy matplotlib
Run: python aoa_figures.py
Run selected figures: python aoa_figures.py --figure 3 --figure 22
Run a separate seeded AOA demonstration: python aoa_figures.py --run-aoa
Outputs: one PNG and one CSV per figure, plus a JSON manifest of their data.

The curves come from the printed transfer functions, with the Example 3
denominator corrected against the benchmark citation. The five published
optimization traces are digitizations of the paper images. The optional
optimizer generates new paths and keeps them out of those figure datasets.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import linear_sum_assignment
from scipy.signal import step


MANUSCRIPT = "Revised MAnuscript.docx"
BENCHMARK_URL = "https://nopr.niscpr.res.in/bitstream/123456789/2650/1/IJEMS%2015%286%29%20447-451.pdf#page=3"
EPSILON = np.finfo(float).eps
COLORS = ["#245d86", "#bc4e24", "#aa7907", "#6a4992", "#317e52", "#077982", "#a94078"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#26364a", "text.color": "#172d46"})

# Coefficient tuples are in descending powers of s.
@dataclass(frozen=True)
class Transfer:
    numerator: tuple
    denominator: tuple
    source: str

    def response(self, omega):
        return np.polyval(self.numerator, 1j * omega) / np.polyval(self.denominator, 1j * omega)

    def unit_step(self, time):
        numerator = np.trim_zeros(np.asarray(self.numerator), "f")
        if not numerator.size:
            return np.zeros_like(time)
        return step((numerator, self.denominator), T=time)[1]

    def unity_feedback(self, controller=None):
        if controller is None:
            n, d = self.numerator, self.denominator
        else:
            n = np.polymul(self.numerator, controller.numerator)
            d = np.polymul(self.denominator, controller.denominator)
        return Transfer(tuple(n), tuple(np.polyadd(d, n)), "Unity negative feedback")

    @property
    def dc_gain(self):
        return self.numerator[-1] / self.denominator[-1]


MODELS = {
    1: {
        "HOS": Transfer((1,7,24,24), (1,10,35,50,24), "Eq. 13"),
        "AOA ROM": Transfer((.7872,2.7905), (1,3.8201,2.7905), "Eq. 14 / Table 2"),
        "EHO": Transfer((3.987,), (1,4.423,4), "Table 2 [16]"),
        "SSOA": Transfer((2.191,5.493), (3.141,8.271,5.5), "Table 2 [17]"),
        "C-PA": Transfer((-.189762,4.5713), (1,4.76187,4.5713), "Table 2 [18]"),
        "SE-GA": Transfer((.7442575,.6991576), (1,1.45771,.6997), "Table 2 [5]"),
        "MPC-MCCF": Transfer((1,3.301), (1,4.1627,3.301), "Table 2 [35]"),
    },
    2: {
        "HOS": Transfer((18,514,5982,36380,122664,222088,185760,40320),
                        (1,36,546,4536,22449,67284,118124,109584,40320), "Eq. 15"),
        "AOA ROM": Transfer((17,5.3203), (1,6.8822,5.3203), "Eq. 16 / Table 5"),
        "E-IPA": Transfer((14.0097,4.5), (1,5.5,4.5), "Table 5 [3]"),
        "FDA": Transfer((17.74,5.793), (1,6.793,5.793), "Table 5 [36]"),
        "ESA-PA": Transfer((24.1144,8), (1,9,8), "Table 5 [37]"),
    },
    3: {
        "HOS": Transfer((28,496,1800,2400), (2,36,204,360,240), "Eq. 17 corrected using Ref. [38]"),
        "AOA ROM": Transfer((11.7946,12.1180), (1,2.0447,1.2399), "Eq. 18 / Table 8"),
        "E-IPA": Transfer((8.808,19.0083), (1,2.3066,1.9007), "Table 8 [3]"),
        "C-PA": Transfer((2.8863,51.4892), (1,4.15032,5.14892), "Table 8 [18]"),
        "D-FDA": Transfer((70.588,), (1,5.2941,7.0588), "Table 8 [38]"),
    },
    4: {
        "HOS": Transfer((1,12,54,72), (1,18,97,180,100), "Eq. 19"),
        "AOA ROM": Transfer((.8373,8.5511), (1,13.5202,11.8222), "Eq. 20"),
    },
}
PID = Transfer((.0011,10.5931,10), (1,0), "Eq. 21")
STEP_FIGURES = {3:1, 8:2, 13:3}
BODE_FIGURES = {4:1, 9:2, 14:3}
LOCUS_FIGURES = {6:1, 11:2, 16:3, 19:4}
NYQUIST_FIGURES = {7:1, 12:2, 17:3, 20:4}
CONVERGENCE_FIGURES = {5:(1,"ISE"), 10:(2,"ISE"), 15:(3,"ISE"), 18:(4,"ISE"), 21:(4,"ITAE")}
AXIS_LIMITS = {1:((-10,2),(-3,3)), 2:((-20,5),(-1,1)),
               3:((-40,5),(-8,8)), 4:((-40,5),(-5,4))}

# Labels and normalized layout positions for the redrawn flowchart.
FLOW_NODES = {
    "start": ("Start", .50,.96),
    "setup": ("Set parameters and initialize candidates", .50,.86),
    "continue": ("Iterations remaining?", .50,.73),
    "fitness": ("Evaluate fitness and record best", .50,.61),
    "thresholds": ("Update MOA and MOP", .50,.51),
    "phase": ("r1 > MOA?", .50,.41),
    "explore": ("r2 > 0.5?", .26,.31),
    "exploit": ("r3 > 0.5?", .75,.31),
    "div": ("Division", .13,.20), "mul": ("Multiplication", .36,.20),
    "sub": ("Subtraction", .64,.20), "add": ("Addition", .86,.20),
    "advance": ("Advance iteration", .50,.075),
    "finish": ("Return best solution", .84,.73),
    "end": ("End", .84,.61),
}
FLOW_EDGES = [
    ("start","setup",""), ("setup","continue",""), ("continue","fitness","Yes"),
    ("continue","finish","No"), ("finish","end",""), ("fitness","thresholds",""),
    ("thresholds","phase",""), ("phase","explore","Yes"), ("phase","exploit","No"),
    ("explore","div","Yes"), ("explore","mul","No"),
    ("exploit","sub","Yes"), ("exploit","add","No"),
    ("div","advance",""), ("mul","advance",""), ("sub","advance",""),
    ("add","advance",""), ("advance","continue","Repeat"),
]
OPERATORS = [
    ("Exploration","r1 > MOA","Division","r2 > 0.5",1,1),
    ("Exploration","r1 > MOA","Multiplication","r2 ≤ 0.5",1,-1),
    ("Exploitation","r1 ≤ MOA","Subtraction","r3 > 0.5",-1,1),
    ("Exploitation","r1 ≤ MOA","Addition","r3 ≤ 0.5",-1,-1),
]

# Approximate y values read from the manuscript raster, at iterations 1–100.
# Data are independent of the simulation and of the optional AOA demonstration.
DIGITIZED = {
    5: (0.00027905, [
        0.008425, 0.007128, 0.006894, 0.006894, 0.00664, 0.005146, 0.004372, 0.004246, 0.004158,
        0.003533, 0.00255, 0.002405, 0.002405, 0.002405, 0.002405, 0.002405, 0.002395, 0.00224,
        0.002203, 0.002001, 0.001968, 0.001512, 0.0003825, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796, 0.0002796,
        0.0002796, 0.0002796,
    ]),
    10: (0.00074463, [
        0.4239, 0.4134, 0.3553, 0.3435, 0.3378, 0.2977, 0.1938, 0.1738, 0.1723, 0.1652, 0.1506,
        0.1481, 0.1339, 0.1316, 0.1305, 0.1103, 0.1076, 0.1058, 0.1049, 0.1049, 0.09972, 0.07813,
        0.07304, 0.07304, 0.07304, 0.07182, 0.06715, 0.06493, 0.06278, 0.0607, 0.05396, 0.05217,
        0.04836, 0.04716, 0.04446, 0.04409, 0.04299, 0.03664, 0.03543, 0.03543, 0.03312, 0.03312,
        0.03312, 0.03312, 0.03312, 0.03312, 0.03045, 0.01869, 0.01718, 0.01718, 0.01718, 0.01718,
        0.01718, 0.01718, 0.01718, 0.01718, 0.01718, 0.01647, 0.01227, 0.008126, 0.007661,
        0.007661, 0.007661, 0.007661, 0.007661, 0.007661, 0.007661, 0.007661, 0.007661, 0.005426,
        0.001017, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449,
        0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449,
        0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449,
        0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449, 0.0007449,
    ]),
    15: (0.26269, [
        73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59,
        73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.59, 73.0,
        73.0, 73.0, 73.0, 73.0, 73.0, 73.0, 73.0, 71.25, 71.25, 71.25, 71.25, 68.99, 59.18, 47.21,
        31.54, 25.16, 17.5, 7.871, 6.644, 6.644, 6.644, 6.644, 6.644, 6.644, 6.644, 6.644, 6.644,
        6.644, 5.215, 2.327, 1.842, 1.23, 0.3817, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612,
        0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612,
        0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612,
        0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612, 0.2612,
        0.2612, 0.2634,
    ]),
    18: (0.00018856, [
        0.1113, 0.1113, 0.1113, 0.1113, 0.1113, 0.1113, 0.1113, 0.1, 0.04938, 0.03499, 0.03331,
        0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331,
        0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331, 0.03331,
        0.03331, 0.03223, 0.02604, 0.02459, 0.0207, 0.007302, 0.005803, 0.005803, 0.005803,
        0.005803, 0.005803, 0.005803, 0.005803, 0.005803, 0.005803, 0.005803, 0.005803, 0.005803,
        0.005803, 0.005803, 0.005803, 0.005803, 0.005006, 0.002014, 0.001241, 0.0006439,
        0.0002569, 0.0001896, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881,
        0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881,
        0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881,
        0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881,
        0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881, 0.0001881,
        0.0001881, 0.0001881, 0.0001881,
    ]),
    21: (0.022022, [
        0.1409, 0.1409, 0.1256, 0.06839, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016,
        0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016,
        0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.06016, 0.05874, 0.04948,
        0.04779, 0.04779, 0.04779, 0.04779, 0.04779, 0.04779, 0.04769, 0.04657, 0.04636, 0.04636,
        0.04517, 0.04498, 0.04391, 0.04382, 0.04382, 0.04316, 0.04026, 0.03965, 0.03965, 0.03965,
        0.03948, 0.03822, 0.03797, 0.03797, 0.03797, 0.03797, 0.03772, 0.03699, 0.03691, 0.03691,
        0.03628, 0.03262, 0.03198, 0.03198, 0.03198, 0.03198, 0.03198, 0.03185, 0.03056, 0.03043,
        0.03043, 0.03043, 0.03043, 0.03043, 0.03043, 0.03043, 0.03023, 0.02857, 0.0273, 0.02324,
        0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206,
        0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206, 0.02206,
    ]),
}


def axes():
    fig, ax = plt.subplots(figsize=(8.0, 4.65), layout="constrained")
    return fig, ax


def grid(ax):
    ax.grid(True, linewidth=.65, alpha=.24)
    ax.set_axisbelow(True)


def phase_figure():
    fig, ax = axes()
    ax.set_xlim(-1.85,1.85)
    ax.set_ylim(-1.45,1.46)
    ax.set_axis_off()
    for phase, condition, operator, branch, side, level in OPERATORS:
        x, y = side*.98, level*.52
        col = COLORS[0] if side == 1 else COLORS[1]
        ax.text(x,y,operator+"\n"+branch,ha="center",va="center",
                bbox={"boxstyle":"round,pad=.55","fc":"#f0f4f8","ec":col,"lw":1.0})
        ax.add_patch(FancyArrowPatch((0,0),(x-side*.43,y-level*.11),
                     color=col,arrowstyle="-|>",mutation_scale=12,lw=1.1))
    ax.text(0,0,"MOA\ndecision",ha="center",va="center",
            bbox={"boxstyle":"round,pad=.46","fc":"white","ec":"#283d56"})
    for x, phase, cond in [(-.98,"Exploitation","r1 ≤ MOA"),(.98,"Exploration","r1 > MOA")]:
        ax.text(x,1.13,phase+"\n"+cond,ha="center",va="center",weight="bold")
    return fig, ["Phase","Phase condition","Operator","Operator condition","Horizontal side","Vertical side"], OPERATORS


def flow_figure():
    fig, ax = plt.subplots(figsize=(9,8),layout="constrained")
    ax.set(xlim=(0,1),ylim=(0,1.02))
    ax.set_axis_off()
    dimensions={}
    for key,(label,x,y) in FLOW_NODES.items():
        decision = key in {"continue","phase","explore","exploit"}
        width=.20 if decision else min(.41, max(.10,.028+len(label)*.009))
        height=.056
        dimensions[key]=(width,height)
        if decision:
            points=[(x-width/2,y),(x,y+height/2),(x+width/2,y),(x,y-height/2)]
            ax.add_patch(Polygon(points,fc="#e8f0f7",ec="#406887",lw=1.2,zorder=2))
        else:
            ax.add_patch(FancyBboxPatch((x-width/2,y-height/2),width,height,
                         fc="#f3f5f7",ec="#547087",lw=1.1,boxstyle="round,pad=.004",zorder=2))
        ax.text(x,y,label,ha="center",va="center",fontsize=9,zorder=3)
    for origin,target,label in FLOW_EDGES:
        _,x1,y1=FLOW_NODES[origin]
        _,x2,y2=FLOW_NODES[target]
        w1,h1=dimensions[origin]
        w2,h2=dimensions[target]
        if label=="Repeat":
            route=[(x1-w1/2,y1),(.065,y1),(.065,y2),(x2-w2/2,y2)]
            ax.plot([p[0] for p in route[:-1]],[p[1] for p in route[:-1]],
                    lw=.95,color="#526979")
            a,b=route[-2:]
        elif abs(y1-y2)<1e-8:
            a,b=(x1+w1/2,y1),(x2-w2/2,y2)
        else:
            a,b=(x1,y1-h1/2),(x2,y2+h2/2)
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=11,
                                     lw=.95,color="#526979",zorder=1))
        if label and label!="Repeat":
            ax.text((a[0]+b[0])/2+.015,(a[1]+b[1])/2+.004,label,
                    fontsize=8,backgroundcolor="white",zorder=4)
    rows=[("Node",k,label,None,x,y) for k,(label,x,y) in FLOW_NODES.items()]
    rows.extend(("Edge",a,caption,b,None,None) for a,b,caption in FLOW_EDGES)
    return fig, ["Record type","Node / from ID","Label / condition","To ID","Layout X","Layout Y"], rows


def step_figure(example):
    systems=MODELS[example]
    time=np.linspace(0,10 if example==1 else 8,801)
    fig,ax=axes()
    columns=[time]
    for i,(label,model) in enumerate(systems.items()):
        curve=model.unit_step(time)
        columns.append(curve)
        ax.plot(time,curve,label=label,color=COLORS[i],lw=1.6)
    ax.set(xlabel="Time (s)",ylabel="Unit-step response",xlim=(0,time[-1]))
    ax.legend(fontsize=8,ncol=2,loc="lower right")
    grid(ax)
    return fig, ["Time (s)",*systems], np.column_stack(columns).tolist()


def bode_figure(example):
    systems=MODELS[example]
    omega=np.geomspace(.01,1000,601)
    fig,(mag,phase)=plt.subplots(2,1,figsize=(8.4,6.6),sharex=True,layout="constrained")
    headers=["Frequency (rad/s)"]
    columns=[omega]
    for i,(label,model) in enumerate(systems.items()):
        h=model.response(omega)
        magnitude=20*np.log10(np.abs(h))
        degrees=np.degrees(np.unwrap(np.angle(h)))
        if example==1 and label=="C-PA":
            # The source plot displays this right-half-plane-zero branch shifted by 360°.
            degrees+=360
        mag.semilogx(omega,magnitude,label=label,color=COLORS[i],lw=1.5)
        phase.semilogx(omega,degrees,color=COLORS[i],lw=1.5)
        headers.extend((f"{label} (dB)",f"{label} (deg)"))
        columns.extend((magnitude,degrees))
    mag.set_ylabel("Magnitude (dB)")
    phase.set(xlabel="Frequency (rad/s)",ylabel="Phase (degrees)")
    mag.legend(fontsize=8,ncol=2)
    grid(mag)
    grid(phase)
    return fig,headers,np.column_stack(columns).tolist()


def gain_roots(model, gain_values):
    roots=np.asarray([np.roots(np.polyadd(model.denominator,k*np.asarray(model.numerator)))
                      for k in gain_values],dtype=complex)
    ordered=np.empty_like(roots)
    ordered[0]=np.sort_complex(roots[0])
    for i in range(1,len(gain_values)):
        _, permutation=linear_sum_assignment(np.abs(ordered[i-1,:,None]-roots[i,None,:]))
        ordered[i]=roots[i,permutation]
    return ordered


def locus_figure(example):
    fig,ax=axes()
    gains=np.r_[0.,np.geomspace(1e-7,2e3,800)]
    records=[]
    for i, label in enumerate(("HOS","AOA ROM")):
        model=MODELS[example][label]
        paths=gain_roots(model,gains)
        for j,trace in enumerate(paths.T,1):
            ax.plot(trace.real,trace.imag,label=label if j==1 else None,c=COLORS[i],lw=1.35)
            records.extend((label,"Locus",j,float(k),float(z.real),float(z.imag)) for k,z in zip(gains,trace))
        for kind,points,marker in [("Pole",np.roots(model.denominator),"x"),
                                   ("Zero",np.roots(model.numerator),"o")]:
            if marker=="o":
                ax.scatter(points.real,points.imag,marker=marker,s=39,edgecolors=COLORS[i],facecolors="none")
            else:
                ax.scatter(points.real,points.imag,marker=marker,s=39,c=COLORS[i])
            records.extend((label,kind,int(j),None,float(z.real),float(z.imag))
                           for j,z in enumerate(points,1))
    xlim,ylim=AXIS_LIMITS[example]
    ax.set(xlabel="Real part (1/s)",ylabel="Imaginary part (1/s)",xlim=xlim,ylim=ylim)
    ax.axvline(0,color="#7a8690",lw=.8)
    ax.axhline(0,color="#7a8690",lw=.8)
    ax.legend(loc="upper left")
    grid(ax)
    return fig,["System","Point type","Branch / index","Gain K","Real part (1/s)","Imaginary part (1/s)"],records


def nyquist_figure(example):
    fig,ax=axes()
    w=np.r_[0.,np.geomspace(1e-4,1e3,701)]
    omega=np.r_[-w[:0:-1],w]
    columns=[omega]
    names=["Signed frequency (rad/s)"]
    for i,label in enumerate(("HOS","AOA ROM")):
        z=MODELS[example][label].response(omega)
        ax.plot(z.real,z.imag,label=label,c=COLORS[i],lw=1.55)
        columns.extend((z.real,z.imag))
        names.extend((f"{label} real",f"{label} imaginary"))
    ax.scatter([-1],[0],marker="+",c="#9d2836",s=58,label="Critical point (−1, 0)")
    ax.axvline(0,color="#7a8690",lw=.8)
    ax.axhline(0,color="#7a8690",lw=.8)
    ax.set(xlabel="Real part",ylabel="Imaginary part")
    ax.legend(fontsize=8)
    grid(ax)
    return fig,names,np.column_stack(columns).tolist()


def convergence_figure(number):
    fig,ax=axes()
    final,digitized=DIGITIZED[number]
    _,objective=CONVERGENCE_FIGURES[number]
    iterations=np.arange(1,len(digitized)+1)
    ax.semilogy(iterations,digitized,c=COLORS[0],label="Digitized manuscript curve")
    ax.scatter(100,final,c=COLORS[1],s=38,zorder=4,label=f"Reported endpoint: {final:.8g}")
    ax.set(xlabel="Iteration",ylabel=objective,xlim=(0,101))
    ax.legend(fontsize=8)
    grid(ax)
    return fig,["Iteration",f"Approximate {objective}",f"Reported final {objective}"],[
        (int(i),j,final if i==100 else None) for i,j in zip(iterations,digitized)]


def controlled_step():
    model=MODELS[4]["AOA ROM"]
    without=model.unity_feedback()
    with_pid=model.unity_feedback(PID)
    time=np.linspace(0,8,801)
    a=without.unit_step(time)
    b=with_pid.unit_step(time)
    fig,ax=axes()
    ax.plot(time,a,"--",c=COLORS[1],label="ROM without PID")
    ax.plot(time,b,c=COLORS[0],label="ROM with PID")
    ax.axhline(1,c="#627082",lw=.75,ls=":",label="Unit reference")
    ax.set(xlabel="Time (s)",ylabel="Closed-loop unit-step response",xlim=(0,8))
    ax.legend(loc="lower right")
    grid(ax)
    return fig,["Time (s)","ROM without PID","ROM with PID","Unit reference"],np.column_stack(
        (time,a,b,np.ones_like(time))).tolist()


def figure_info(number):
    if number==1:
        return "AOA search phases","Diagram redraw","Branch conditions in Fig. 2 and Algorithm 1 govern the operator mapping."
    if number==2:
        return "AOA workflow","Diagram redraw","Node and edge records describe the original decision flow."
    if number in CONVERGENCE_FIGURES:
        ex,obj=CONVERGENCE_FIGURES[number]
        task="PID tuning" if number==21 else "model reduction"
        return (f"Example {ex} — {task} convergence ({obj})","Digitized raster",
                "Approximate curve from the embedded image. The reported final value is a separate field.")
    for figures,name in [(STEP_FIGURES,"Step response"),(BODE_FIGURES,"Bode magnitude and phase"),
                         (LOCUS_FIGURES,"Root locus"),(NYQUIST_FIGURES,"Nyquist response")]:
        if number in figures:
            ex=figures[number]
            note="Computed from the printed transfer functions and explicit sampling grids."
            if ex==3:
                note+=" Example 3 HOS denominator uses the cited benchmark correction."
            if number==4:
                note+=" The C-PA phase is shown on the source plot’s +360-degree branch."
            if number in LOCUS_FIGURES:
                note+=" Locus poles solve D(s) + K N(s) = 0."
            return f"Example {ex} — {name}","Equation-based",note
    if number==22:
        return ("Example 4 — Closed-loop ROM step responses","Equation-based",
                "Unity negative feedback of the ROM, with and without the Eq. 21 PID. Full coefficient precision is carried through the algebra.")
    raise ValueError(f"Unknown figure: {number}")


def create_figure(number):
    if number==1:
        return phase_figure()
    if number==2:
        return flow_figure()
    if number==22:
        return controlled_step()
    if number in CONVERGENCE_FIGURES:
        return convergence_figure(number)
    for figures,builder in [(STEP_FIGURES,step_figure),(BODE_FIGURES,bode_figure),
                            (LOCUS_FIGURES,locus_figure),(NYQUIST_FIGURES,nyquist_figure)]:
        if number in figures:
            return builder(figures[number])
    raise ValueError(f"Unknown figure: {number}")


def aoa(objective, dimension, seed, population=20, iterations=100, lower=0., upper=20.):
    """Run a seeded implementation of the four-operator workflow.

    Read the reported 0.1–1 range as the linear MOA schedule. Calculate MOP
    separately via Eq. 4, as the table labels the range MOP while Eq. 3 needs
    MOA endpoints. This interpretation affects only the independent demo.
    """
    rng=np.random.default_rng(seed)
    agents=rng.uniform(lower,upper,(population,dimension))
    score=np.array([objective(x) for x in agents])
    i=np.argmin(score)
    best,best_score=agents[i].copy(),float(score[i])
    history=[]
    offset=(upper-lower)*.6+lower
    for t in range(1,iterations+1):
        moa=.1+.9*t/iterations
        mop=1-(t/iterations)**(1/5)
        r1,r2,r3=rng.random((3,population,dimension))
        explore=np.where(r2>.5,best*offset/(mop+EPSILON),best*mop*offset)
        exploit=np.where(r3>.5,best-mop*offset,best+mop*offset)
        agents=np.clip(np.where(r1>moa,explore,exploit),lower,upper)
        score=np.array([objective(x) for x in agents])
        i=np.argmin(score)
        if score[i]<best_score:
            best,best_score=agents[i].copy(),float(score[i])
        history.append((t,best_score))
    return best, history


def rom_objective(example):
    reference=MODELS[example]["HOS"]
    time=np.linspace(0,10 if example==1 else 8,321)
    target=reference.unit_step(time)
    def objective(x):
        b1,b0,a1,a0=x
        if min(a1,a0)<=1e-8:
            return float("inf")
        y=Transfer((b1,b0),(1,a1,a0),"AOA candidate").unit_step(time)
        return float(trapezoid((target-y)**2,time))
    return objective


def pid_objective():
    model=MODELS[4]["AOA ROM"]
    time=np.linspace(0,8,321)
    def objective(x):
        kp,ki,kd=x
        candidate=Transfer((kd,kp,ki),(1,0),"AOA candidate")
        closed=model.unity_feedback(candidate)
        if np.max(np.roots(closed.denominator).real)>=0:
            return float("inf")
        y=closed.unit_step(time)
        return float(trapezoid(time*np.abs(1-y),time))
    return objective


def write_csv(path, header, rows):
    with path.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def run_demonstration(output, seed):
    tasks=[(f"Example {i} ROM",rom_objective(i),4) for i in MODELS]
    tasks.append(("Example 4 PID",pid_objective(),3))
    rows=[]
    for index,(name,objective,dimension) in enumerate(tasks):
        actual_seed=seed+index
        best,history=aoa(objective,dimension,actual_seed)
        rows.extend((name,actual_seed,t,score) for t,score in history)
        print(f"{name}, seed {actual_seed}, objective {history[-1][1]:.8g}, vector {best.tolist()}")
    write_csv(output/"Independent_AOA_runs.csv",["Task","Seed","Iteration","Best objective"],rows)


def model_data():
    rows=[(ex,label,", ".join(map(str,m.numerator)),", ".join(map(str,m.denominator)),m.source)
          for ex,systems in MODELS.items() for label,m in systems.items()]
    rows.append((4,"PID",", ".join(map(str,PID.numerator)),", ".join(map(str,PID.denominator)),PID.source))
    for label,m in [("ROM without PID",MODELS[4]["AOA ROM"].unity_feedback()),
                    ("ROM with PID",MODELS[4]["AOA ROM"].unity_feedback(PID)),
                    ("HOS with PID",MODELS[4]["HOS"].unity_feedback(PID))]:
        rows.append((4,label,", ".join(f"{a:.12g}" for a in m.numerator),
                     ", ".join(f"{a:.12g}" for a in m.denominator),m.source))
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output",type=Path,default=Path("aoa_output"))
    parser.add_argument("--figure",type=int,choices=range(1,23),action="append")
    parser.add_argument("--run-aoa",action="store_true",help="Generate independent AOA runs; adds one CSV")
    parser.add_argument("--seed",type=int,default=70193,help="Base seed for the independent AOA runs")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    manifest={"manuscript":MANUSCRIPT,"benchmark":BENCHMARK_URL,"models":model_data(),"figures":[]}
    for number in dict.fromkeys(args.figure or range(1,23)):
        title, origin, note=figure_info(number)
        fig,columns,rows=create_figure(number)
        fig.suptitle(f"Figure {number}. {title}",fontsize=13,weight="bold")
        stem=f"Figure_{number:02d}"
        fig.savefig(args.output/f"{stem}.png",dpi=240,facecolor="white")
        plt.close(fig)
        write_csv(args.output/f"{stem}.csv",columns,rows)
        manifest["figures"].append(dict(number=number,title=title,origin=origin,note=note,
                                        columns=columns,rows=rows))
    (args.output/"figure_data.json").write_text(json.dumps(manifest,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    if args.run_aoa:
        run_demonstration(args.output,args.seed)
    print(f"Wrote {len(manifest['figures'])} figure PNGs and matching CSVs to {args.output}")


if __name__=="__main__":
    main()
