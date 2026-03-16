"""Rule-based disease risk interpretation layer."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _level(score: int) -> str:
    if score >= 3:
        return "High"
    if score == 2:
        return "Medium"
    return "Low"


def assess_disease_risks(x_row: pd.Series) -> list[dict[str, Any]]:
    """Create disease risk labels from patient features.

    This is a heuristic triage layer for decision support messaging.
    """
    age = float(x_row["age"])
    systolic_bp = float(x_row["systolic_bp"])
    diastolic_bp = float(x_row["diastolic_bp"])
    heart_rate = float(x_row["heart_rate"])
    glucose = float(x_row["glucose"])
    creatinine = float(x_row["creatinine"])
    wbc = float(x_row["wbc"])
    spo2 = float(x_row["spo2"])
    respiratory_rate = float(x_row["respiratory_rate"])
    temperature = float(x_row["temperature"])

    out: list[dict[str, Any]] = []

    # Diabetes / poor glycemic control
    dm_score = 0
    dm_reasons = []
    if glucose >= 200:
        dm_score += 2
        dm_reasons.append("glucose is very high (>=200)")
    elif glucose >= 140:
        dm_score += 1
        dm_reasons.append("glucose is above normal (>=140)")
    if age >= 60:
        dm_score += 1
        dm_reasons.append("age adds metabolic risk")
    out.append(
        {
            "disease": "Diabetes / Hyperglycemia risk",
            "risk_level": _level(dm_score),
            "risk_score": dm_score,
            "reasons": dm_reasons or ["no strong glucose-related trigger"],
            "advice": "You may suffer from glucose dysregulation; consider diabetes evaluation."
            if dm_score >= 2
            else "Current features do not indicate strong diabetes risk.",
        }
    )

    # Hypertension / cardiovascular strain
    htn_score = 0
    htn_reasons = []
    if systolic_bp >= 140 or diastolic_bp >= 90:
        htn_score += 2
        htn_reasons.append("blood pressure is in hypertensive range")
    elif systolic_bp >= 130 or diastolic_bp >= 80:
        htn_score += 1
        htn_reasons.append("blood pressure is elevated")
    if heart_rate > 100:
        htn_score += 1
        htn_reasons.append("heart rate is high")
    out.append(
        {
            "disease": "Hypertension / cardiovascular risk",
            "risk_level": _level(htn_score),
            "risk_score": htn_score,
            "reasons": htn_reasons or ["vitals do not show strong cardiovascular trigger"],
            "advice": "You may suffer from blood pressure related disease; consider cardiovascular checkup."
            if htn_score >= 2
            else "Current features show low cardiovascular strain risk.",
        }
    )

    # Hypotension / weakness-like perfusion risk
    hypo_score = 0
    hypo_reasons = []
    if systolic_bp < 90 or diastolic_bp < 60:
        hypo_score += 2
        hypo_reasons.append("blood pressure is low")
    elif systolic_bp < 100:
        hypo_score += 1
        hypo_reasons.append("blood pressure is borderline low")
    if heart_rate > 100:
        hypo_score += 1
        hypo_reasons.append("tachycardia may indicate compensatory stress")
    out.append(
        {
            "disease": "Hypotension / weakness risk",
            "risk_level": _level(hypo_score),
            "risk_score": hypo_score,
            "reasons": hypo_reasons or ["no low-blood-pressure trigger"],
            "advice": "You may suffer from weakness, dizziness, or poor perfusion risk due to low blood pressure."
            if hypo_score >= 2
            else "Current features indicate low hypotension-related weakness risk.",
        }
    )

    # Kidney dysfunction
    kidney_score = 0
    kidney_reasons = []
    if creatinine >= 1.8:
        kidney_score += 2
        kidney_reasons.append("creatinine is markedly high")
    elif creatinine >= 1.3:
        kidney_score += 1
        kidney_reasons.append("creatinine is mildly high")
    if age >= 65:
        kidney_score += 1
        kidney_reasons.append("older age increases kidney vulnerability")
    out.append(
        {
            "disease": "Kidney dysfunction risk",
            "risk_level": _level(kidney_score),
            "risk_score": kidney_score,
            "reasons": kidney_reasons or ["no strong kidney-risk trigger"],
            "advice": "You may suffer from kidney impairment; consider renal function testing."
            if kidney_score >= 2
            else "Current features indicate low kidney dysfunction risk.",
        }
    )

    # Respiratory compromise
    resp_score = 0
    resp_reasons = []
    if spo2 < 92:
        resp_score += 2
        resp_reasons.append("oxygen saturation is low")
    elif spo2 < 95:
        resp_score += 1
        resp_reasons.append("oxygen saturation is borderline")
    if respiratory_rate > 24:
        resp_score += 1
        resp_reasons.append("respiratory rate is elevated")
    out.append(
        {
            "disease": "Respiratory compromise risk",
            "risk_level": _level(resp_score),
            "risk_score": resp_score,
            "reasons": resp_reasons or ["respiratory signals are currently stable"],
            "advice": "You may suffer from respiratory illness; consider pulmonary evaluation."
            if resp_score >= 2
            else "Current features indicate low respiratory compromise risk.",
        }
    )

    # Infection / sepsis-like inflammatory risk
    inf_score = 0
    inf_reasons = []
    if temperature >= 38.0 or temperature < 36.0:
        inf_score += 1
        inf_reasons.append("temperature is abnormal")
    if wbc >= 12.0 or wbc < 4.0:
        inf_score += 1
        inf_reasons.append("WBC suggests inflammatory response")
    if heart_rate > 100:
        inf_score += 1
        inf_reasons.append("tachycardia present")
    if respiratory_rate > 22:
        inf_score += 1
        inf_reasons.append("tachypnea present")
    out.append(
        {
            "disease": "Infection / sepsis-like risk",
            "risk_level": _level(inf_score),
            "risk_score": inf_score,
            "reasons": inf_reasons or ["no strong infection trigger"],
            "advice": "You may suffer from active infection risk; clinical assessment is recommended."
            if inf_score >= 2
            else "Current features show low infection risk.",
        }
    )

    return out
