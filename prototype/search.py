"""
search.py — 갈보 최적 위치 탐색 알고리즘 (프로젝트의 두뇌, = DTDx_findGalvoMax)

목표: 최소한의 '측정 횟수'로, 빛이 최대로 커플링되는 갈보 (Vx,Vy) 를 찾는다.
      (측정 = 갈보 이동 + 포토다이오드 읽기 = 실제 하드웨어에서 가장 비싼 동작)

구현한 전략 (프로젝트 요구사항과 대응):
    1) grid_scan          : baseline (brute-force raster) — 비교용
    2) pattern_search     : compass(coordinate) search, step size 를 줄여가며 봉우리 추적
    3) gradient step      : 주변 4점에서 국소 gradient 추정 -> 봉우리 방향으로 가속 (gradient-informed)
    4) parabolic refine   : 마지막에 2차 곡면 보간으로 sub-step 최적점 정밀화 (interpolation)
    5) early termination  : 개선폭/스텝이 임계치 이하 or ADC 포화 시 조기 종료

모든 함수는 hardware.measure(Vx,Vy) 만 호출하므로, 시뮬레이터/실물에서 동일하게 동작.
"""

from __future__ import annotations
import numpy as np
from hardware import GALVO_MIN, GALVO_MAX, ADC_MAX


class SearchResult:
    def __init__(self):
        self.best_xy = None          # 찾은 최적 갈보 (Vx,Vy)
        self.best_val = -1           # 그 위치의 포토다이오드 값
        self.n_measurements = 0      # 사용한 측정 횟수 (수렴 속도 지표)
        self.trajectory = []         # [(Vx,Vy,val), ...] 시각화/디버깅용
        self.terminated_early = False

    def _log(self, x, y, v):
        self.trajectory.append((x, y, v))
        if v > self.best_val:
            self.best_val, self.best_xy = v, (x, y)


def _clip(v):
    return int(np.clip(v, GALVO_MIN, GALVO_MAX))


# ---------------------------------------------------------------------------
# 1) Baseline: 격자 전수 스캔 (raster grid scan)
# ---------------------------------------------------------------------------
def grid_scan(hw, center, half_range, step):
    """center 주변 ±half_range 를 step 간격으로 전부 훑는다. 느리지만 확실. 비교 기준."""
    res = SearchResult()
    cx, cy = center
    xs = np.arange(cx - half_range, cx + half_range + 1, step)
    ys = np.arange(cy - half_range, cy + half_range + 1, step)
    for y in ys:
        for x in xs:
            v = hw.measure(_clip(x), _clip(y))
            res._log(_clip(x), _clip(y), v)
    res.n_measurements = len(res.trajectory)
    return res


# ---------------------------------------------------------------------------
# 2~5) 적응형 탐색: pattern search + gradient + 보간 + early termination
# ---------------------------------------------------------------------------
def find_galvo_max(hw, start, init_step=1200, min_step=40,
                   max_measurements=120, improve_eps=3.0,
                   saturation_frac=0.98, use_gradient=True, use_refine=True):
    """
    start        : 탐색 시작 갈보 (Vx,Vy)  (설계값/캘리브레이션 기반 추정 위치)
    init_step    : 초기 compass 스텝 (DAC 단위)
    min_step     : 이 스텝 이하로 줄면 수렴으로 간주하고 종료
    max_measurements : 측정 예산 상한 (안전장치)
    improve_eps  : 한 스텝에서 개선폭이 이 값 미만이면 정체로 카운트 (early termination)
    saturation_frac  : ADC 포화(거의 최대) 도달 시 즉시 종료
    use_gradient : 국소 gradient 방향으로 점프 가속 on/off
    use_refine   : 종료 직전 2차 보간 정밀화 on/off
    """
    res = SearchResult()
    x, y = _clip(start[0]), _clip(start[1])
    cur = hw.measure(x, y)
    res._log(x, y, cur)

    step = float(init_step)
    stalled = 0

    while len(res.trajectory) < max_measurements:
        # --- compass(4방향) 샘플 ---
        neighbors = {
            'E': (_clip(x + step), y),
            'W': (_clip(x - step), y),
            'N': (x, _clip(y + step)),
            'S': (x, _clip(y - step)),
        }
        vals = {}
        for k, (nx, ny) in neighbors.items():
            v = hw.measure(nx, ny)
            res._log(nx, ny, v)
            vals[k] = v
            if len(res.trajectory) >= max_measurements:
                break

        # ADC 포화 -> 이미 거의 완벽 정렬, 조기 종료
        if res.best_val >= saturation_frac * ADC_MAX:
            res.terminated_early = True
            break

        best_dir = max(vals, key=vals.get)
        best_neighbor_val = vals[best_dir]

        if best_neighbor_val > cur + improve_eps:
            # 개선됨 -> 그 방향으로 이동
            nx, ny = neighbors[best_dir]

            # (3) gradient-informed 가속: E/W, N/S 차이로 봉우리 방향 추정해 한 번 더 점프
            if use_gradient and len(res.trajectory) < max_measurements - 1:
                gx = vals['E'] - vals['W']
                gy = vals['N'] - vals['S']
                gnorm = np.hypot(gx, gy)
                if gnorm > 1e-6:
                    jump = 1.5 * step
                    jx = _clip(x + jump * gx / gnorm)
                    jy = _clip(y + jump * gy / gnorm)
                    vj = hw.measure(jx, jy)
                    res._log(jx, jy, vj)
                    if vj >= best_neighbor_val:      # 점프가 더 좋으면 채택
                        nx, ny, best_neighbor_val = jx, jy, vj

            x, y, cur = nx, ny, best_neighbor_val
            stalled = 0
        else:
            # 주변이 더 안 좋음 -> 봉우리 근처. 스텝 축소(정밀화)
            step *= 0.5
            stalled += 1
            if step < min_step or stalled >= 3:
                res.terminated_early = True
                break

    # --- (4) parabolic 보간 정밀화: 최적점 근처 3점(가로/세로)으로 2차 꼭짓점 추정 ---
    if use_refine and len(res.trajectory) < max_measurements - 4 and res.best_xy is not None:
        x, y = res.best_xy
        h = max(min_step, 30)
        # X 방향 3점
        vxm = hw.measure(_clip(x - h), y); res._log(_clip(x - h), y, vxm)
        vx0 = res.best_val
        vxp = hw.measure(_clip(x + h), y); res._log(_clip(x + h), y, vxp)
        dx = _parabola_vertex(vxm, vx0, vxp, h)
        # Y 방향 3점
        vym = hw.measure(x, _clip(y - h)); res._log(x, _clip(y - h), vym)
        vy0 = res.best_val
        vyp = hw.measure(x, _clip(y + h)); res._log(x, _clip(y + h), vyp)
        dy = _parabola_vertex(vym, vy0, vyp, h)
        xr, yr = _clip(x + dx), _clip(y + dy)
        vr = hw.measure(xr, yr); res._log(xr, yr, vr)

    res.n_measurements = len(res.trajectory)
    return res


def _parabola_vertex(v_minus, v_center, v_plus, h):
    """세 점 (-h, v_minus), (0, v_center), (+h, v_plus) 에 2차 곡선을 맞춰 꼭짓점 offset 반환."""
    denom = (v_minus - 2 * v_center + v_plus)
    if abs(denom) < 1e-9:
        return 0.0
    offset = 0.5 * h * (v_minus - v_plus) / denom
    # 보간이 폭주하지 않도록 ±h 로 제한
    return float(np.clip(offset, -h, h))
