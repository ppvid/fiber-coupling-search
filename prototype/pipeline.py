"""
pipeline.py — 3단계 파이프라인을 구성별로 실행 (각 단계 on/off → 기여도 측정)

Stage 1 : 모서리 4개 → 어파인 → 나머지 56개 위치 예측 (무신호 탈출)
Stage 2 : 예측 위치에서 pattern_search(+45° pivot)로 국소 정밀 조준
Stage 3 : Bias 순차 전이 (n번 오차를 n+1번 출발선에 반영) + 임계치 조기종료
"""

from __future__ import annotations
import numpy as np
from field import FiberField, fit_affine, N_FIBERS
from search2 import pattern_search, acquire_and_center, Result


def _true_coupling(hw, xy):
    return hw._true_coupling(xy[0], xy[1])   # 노이즈 없는 ground-truth 효율(평가용)


def stage1_affine(field: FiberField):
    """모서리 4개를 acquire → 어파인 적합. (예측함수, 측정횟수, 코너결과) 반환."""
    corners = field.corner_indices()
    n_meas = 0
    true_pts, design_pts = [], []
    corner_results = {}
    for i in corners:
        hw = field.hardware_for(i)
        res = acquire_and_center(hw, field.design[i])
        n_meas += hw.n_measurements
        true_pts.append(res.best_xy)
        design_pts.append(field.design[i])
        corner_results[i] = (res, hw)
    predict = fit_affine(design_pts, true_pts)
    return predict, n_meas, corners, corner_results


def run_pipeline(field: FiberField, use_stage1=True, use_stage3=True,
                 use_pivot=True, threshold=920):
    """
    구성에 따라 60개 섬유를 정렬. 반환: dict(총측정, 섬유별 효율/측정, ...).
    - use_stage1=False : 설계값(raw)에서 바로 출발 (Stage 1 없음 → 무신호 위험)
    - use_stage3=False : 섬유마다 독립 출발 (Bias 전이 없음)
    """
    total_meas = 0
    effs = np.zeros(N_FIBERS)
    meas = np.zeros(N_FIBERS)

    predict = None
    corners, corner_results = [], {}
    if use_stage1:
        predict, s1_meas, corners, corner_results = stage1_affine(field)
        total_meas += s1_meas
        # 코너는 이미 정렬됨 → 결과 기록
        for i in corners:
            res, hw = corner_results[i]
            effs[i] = _true_coupling(hw, res.best_xy)
            meas[i] = hw.n_measurements

    bias = np.zeros(2)                       # Stage 3 누적 오차 벡터
    order = field.serpentine_order()         # 이웃 연속 방문
    for i in order:
        if use_stage1 and i in corners:
            continue                         # 코너는 Stage 1에서 처리됨

        # 출발점 결정
        if use_stage1:
            start = predict(field.design[i])         # 어파인 예측
            if use_stage3:
                start = start + bias                 # + 순차 Bias 보정
        else:
            start = field.design[i]                  # raw 설계값

        hw = field.hardware_for(i)
        res = pattern_search(hw, start, use_pivot=use_pivot, threshold=threshold)
        total_meas += hw.n_measurements
        effs[i] = _true_coupling(hw, res.best_xy)
        meas[i] = hw.n_measurements

        # Stage 3: 이 섬유의 (실제중심 - 예측) 오차를 다음으로 전이 (EMA로 평활)
        if use_stage1 and use_stage3:
            pred_i = predict(field.design[i])
            bias_i = np.array(res.best_xy) - pred_i
            bias = 0.6 * bias_i + 0.4 * bias

    return dict(total_meas=total_meas, effs=effs, meas=meas,
                predict=predict, corners=corners)
