"""
search2.py — Stage 2 탐색 (적응형 GPS + 45° Dynamic Pivot + 임계치 조기종료)
           + 모서리용 coarse-acquire (무신호 지형에서 신호 획득)

모든 함수는 hw.measure(Vx,Vy) 만 호출 → 시뮬레이터/실물 동일.
"""

from __future__ import annotations
import numpy as np
from hardware import GALVO_MIN, GALVO_MAX, ADC_MAX


class Result:
    def __init__(self):
        self.best_xy = None
        self.best_val = -1
        self.n = 0
        self.trajectory = []

    def log(self, x, y, v):
        self.trajectory.append((x, y, v))
        self.n = len(self.trajectory)
        if v > self.best_val:
            self.best_val, self.best_xy = v, (x, y)


def _clip(v):
    return int(np.clip(round(v), GALVO_MIN, GALVO_MAX))


# ---------------------------------------------------------------------------
# Stage 2: compass(동서남북) + 45° 대각(Dynamic Pivot) + 보폭축소 + 임계치 조기종료
# ---------------------------------------------------------------------------
COMPASS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def pattern_search(hw, start, init_step=900, min_step=35,
                   threshold=920, max_meas=200, use_pivot=True, res=None):
    """
    start     : 탐색 시작 갈보 (Vx,Vy)
    threshold : 이 ADC 값 이상이면 '충분히 정렬' → 즉시 종료 (early termination)
    use_pivot : compass 막히면 45° 대각으로 찔러보기 (사선 왜곡 대응)
    res       : 기존 Result에 이어 측정(코너 acquire 후 정밀화 등)
    """
    if res is None:
        res = Result()
    x, y = _clip(start[0]), _clip(start[1])
    cur = hw.measure(x, y); res.log(x, y, cur)

    step = float(init_step)
    while res.n < max_meas and step >= min_step:
        if res.best_val >= threshold:                 # 조기종료: 이미 충분히 정렬됨
            break

        moved = False
        # --- 1) compass 4방향 (if-else 대소비교, 미분 불필요) ---
        best_v, best_p = cur, (x, y)
        for dx, dy in COMPASS:
            if res.n >= max_meas:
                break
            nx, ny = _clip(x + dx * step), _clip(y + dy * step)
            v = hw.measure(nx, ny); res.log(nx, ny, v)
            if v > best_v:
                best_v, best_p = v, (nx, ny)
        if best_v > cur:
            x, y, cur = best_p[0], best_p[1], best_v
            moved = True

        # --- 2) compass 막히면 45° 대각 Dynamic Pivot ---
        if not moved and use_pivot:
            best_v, best_p = cur, (x, y)
            for dx, dy in DIAG:
                if res.n >= max_meas:
                    break
                nx, ny = _clip(x + dx * step), _clip(y + dy * step)
                v = hw.measure(nx, ny); res.log(nx, ny, v)
                if v > best_v:
                    best_v, best_p = v, (nx, ny)
            if best_v > cur:
                x, y, cur = best_p[0], best_p[1], best_v
                moved = True

        # --- 3) 전 방향 개선 없음 → 정점 근처 → 보폭 축소 ---
        if not moved:
            step *= 0.5

    return res


# ---------------------------------------------------------------------------
# 코너용: 무신호 지형에서 신호를 잡기 위한 coarse raster + 정밀화
# ---------------------------------------------------------------------------
def acquire_and_center(hw, coarse_center, coarse_half=4200, coarse_step=750,
                       threshold=920, max_meas=400):
    """설계 위치가 무신호일 수 있는 모서리 섬유용: 넓게 훑어 신호 잡고 → 정밀 조준."""
    res = Result()
    cx, cy = coarse_center
    xs = np.arange(cx - coarse_half, cx + coarse_half + 1, coarse_step)
    ys = np.arange(cy - coarse_half, cy + coarse_half + 1, coarse_step)
    for y in ys:
        for x in xs:
            if res.n >= max_meas:
                break
            v = hw.measure(_clip(x), _clip(y)); res.log(_clip(x), _clip(y), v)
    # 잡은 최고점에서 정밀 조준 이어가기
    pattern_search(hw, res.best_xy, init_step=coarse_step, min_step=35,
                   threshold=threshold, max_meas=max_meas, res=res)
    return res
