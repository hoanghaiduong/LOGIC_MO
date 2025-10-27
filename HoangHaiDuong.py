# -*- coding: utf-8 -*-
# Fuzzy Satisfaction API (Đề 45) — Chuẩn xác, không fallback

from typing import Dict, Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, confloat
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import skfuzzy as fuzz
import skfuzzy.control as ctrl

# ===== 1) Miền & hàm thành viên =====
S = ctrl.Antecedent(np.arange(0, 10.01, 0.01), "service")
W = ctrl.Antecedent(np.arange(0, 10.01, 0.01), "weather")
C = ctrl.Antecedent(np.arange(0, 100.1, 0.1), "crowd")
Y = ctrl.Consequent(np.arange(0, 10.01, 0.01), "satisf")
Y.defuzzify_method = "centroid"

S["kem"] = fuzz.trapmf(S.universe, [0, 0, 2, 4])
S["trungbinh"] = fuzz.trimf(S.universe, [3, 5, 7])
S["tot"] = fuzz.trapmf(S.universe, [6, 8, 10, 10])

W["lanh"] = fuzz.trapmf(W.universe, [0, 0, 2.5, 4.5])
W["mua"] = fuzz.trimf(W.universe, [3.5, 5, 6.5])
W["nang"] = fuzz.trapmf(W.universe, [5.5, 7.5, 10, 10])

C["thap"] = fuzz.trapmf(C.universe, [0, 0, 20, 40])
C["trungbinh"] = fuzz.trimf(C.universe, [30, 50, 70])
C["cao"] = fuzz.trapmf(C.universe, [60, 80, 100, 100])

Y["thap"] = fuzz.trapmf(Y.universe, [0, 0, 2.5, 4])
Y["trungbinh"] = fuzz.trimf(Y.universe, [3.5, 5, 6.5])
Y["cao"] = fuzz.trapmf(Y.universe, [6, 8, 10, 10])

# ===== 2) Đủ 27 luật (3x3x3) =====
rules = []
def R(s, w, c, y):
    rules.append(ctrl.Rule(S[s] & W[w] & C[c], Y[y]))
# crowd = thap
R("tot", "nang", "thap", "cao")
R("tot", "mua", "thap", "trungbinh")
R("tot", "lanh", "thap", "trungbinh")
R("trungbinh", "nang", "thap", "cao")
R("trungbinh", "mua", "thap", "trungbinh")
R("trungbinh", "lanh", "thap", "trungbinh")
R("kem", "nang", "thap", "trungbinh")
R("kem", "mua", "thap", "thap")
R("kem", "lanh", "thap", "thap")
# crowd = trungbinh
R("tot", "nang", "trungbinh", "cao")
R("tot", "mua", "trungbinh", "trungbinh")
R("tot", "lanh", "trungbinh", "trungbinh")
R("trungbinh", "nang", "trungbinh", "trungbinh")
R("trungbinh", "mua", "trungbinh", "trungbinh")
R("trungbinh", "lanh", "trungbinh", "thap")
R("kem", "nang", "trungbinh", "trungbinh")
R("kem", "mua", "trungbinh", "thap")
R("kem", "lanh", "trungbinh", "thap")
# crowd = cao
R("tot", "nang", "cao", "trungbinh")
R("tot", "mua", "cao", "thap")
R("tot", "lanh", "cao", "thap")
R("trungbinh", "nang", "cao", "thap")
R("trungbinh", "mua", "cao", "thap")
R("trungbinh", "lanh", "cao", "thap")
R("kem", "nang", "cao", "thap")
R("kem", "mua", "cao", "thap")
R("kem", "lanh", "cao", "thap")

SYSTEM = ctrl.ControlSystem(rules)


def crisp_to_label(y: float) -> str:
    mem = {
        "thap": fuzz.interp_membership(Y.universe, Y["thap"].mf, y),
        "trungbinh": fuzz.interp_membership(Y.universe, Y["trungbinh"].mf, y),
        "cao": fuzz.interp_membership(Y.universe, Y["cao"].mf, y),
    }
    return max(mem, key=mem.get)


def memberships(y: float) -> Dict[str, float]:
    return {
        "thap": float(fuzz.interp_membership(Y.universe, Y["thap"].mf, y)),
        "trungbinh": float(fuzz.interp_membership(Y.universe, Y["trungbinh"].mf, y)),
        "cao": float(fuzz.interp_membership(Y.universe, Y["cao"].mf, y)),
    }


def infer_once(sv: float, wt: float, cr: float) -> float:
    sim = ctrl.ControlSystemSimulation(SYSTEM)
    sim.input["service"] = sv
    sim.input["weather"] = wt
    sim.input["crowd"] = cr
    sim.compute()  # Với 27 luật, luôn có kết quả hợp lệ
    y = float(sim.output["satisf"])
    if np.isnan(y) or np.isinf(y):
        raise ValueError("Defuzzification invalid (NaN/Inf)")
    return y


# ===== 3) FastAPI =====
class InferIn(BaseModel):
    service: confloat(ge=0, le=10) = Field(..., description="0..10")
    weather: confloat(ge=0, le=10) = Field(..., description="0..10")
    crowd: confloat(ge=0, le=100) = Field(..., description="0..100")


class InferOut(BaseModel):
    satisfaction: float
    label: Literal["thap", "trungbinh", "cao"]
    memberships: Dict[str, float]


app = FastAPI(title="Fuzzy Satisfaction API (De45)")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/infer", response_model=InferOut)
def infer(x: InferIn):
    try:
        y = infer_once(float(x.service), float(x.weather), float(x.crowd))
        return InferOut(
            satisfaction=y, label=crisp_to_label(y), memberships=memberships(y)
        )
    except ValueError as e:
        # lỗi tính toán (hiếm khi xảy ra với 27 luật) → 500 có thông điệp rõ
        raise HTTPException(status_code=500, detail=str(e))
