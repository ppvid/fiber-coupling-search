"""
field.py — 60개 섬유 '전체 판'의 왜곡 모델 (Stage 1·3 검증의 핵심)

이전 run_demo.py는 섬유마다 '독립 랜덤' 오차를 줬는데, 그건 Stage 1(어파인)·
Stage 3(Bias 전이)의 전제(왜곡이 구조적·연속적)와 안 맞았다.

여기서는 실제 갈보→섬유 매핑에 맞게 왜곡을 3성분으로 만든다:
    실제 최적점 = 어파인(회전+스케일+전단+평행이동) × 설계격자   ← 큰 구조적 왜곡  (Stage 1이 잡음)
                 + 비선형(핀쿠션, 갈보 광각 왜곡)                 ← 부드러운 잔차   (Stage 3가 추적)
                 + 섬유별 소량 지터                              ← 작은 독립 오차  (Stage 2가 마무리)

설계값(algorithm이 아는 값)에서 출발하면 큰 어파인 때문에 대부분 '무신호'가 되고,
그래서 Stage 1로 먼저 판 전체 왜곡을 잡아야 한다 — 이 상황을 재현한다.
"""

from __future__ import annotations
import numpy as np
from hardware import SimulatedHardware

# --- 설계 격자 (algorithm이 아는 값) ---
N_ROWS, N_COLS = 6, 10
N_FIBERS = N_ROWS * N_COLS
X0, Y0, PITCH = 20000, 20000, 4000      # 설계 격자 시작점 / 간격 (DAC)
SIGMA = 800                              # 커플링 봉우리 폭 (DAC)


class FiberField:
    """설계 격자 + 구조적 왜곡을 관리하고, 섬유별 시뮬레이터를 생성한다."""

    def __init__(self, seed=7,
                 theta_deg=3.0, scale=1.05, shear=0.03,
                 tx=2600, ty=-1900, k_nl=6e-11, jitter_std=110):
        self.rng = np.random.default_rng(seed)
        self.sigma = SIGMA

        # 설계 격자 좌표 (섬유 i의 '이론상' 위치)
        self.design = np.zeros((N_FIBERS, 2))
        for r in range(N_ROWS):
            for c in range(N_COLS):
                self.design[r * N_COLS + c] = (X0 + c * PITCH, Y0 + r * PITCH)
        self.center = self.design.mean(axis=0)

        # --- 구조적 왜곡 파라미터 ---
        th = np.radians(theta_deg)
        self.R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        self.M = np.array([[scale, shear], [shear, scale]])   # 스케일+전단
        self.t = np.array([tx, ty])                            # 평행이동
        self.k_nl = k_nl                                       # 핀쿠션 비선형 계수
        self.jitter = self.rng.normal(0, jitter_std, (N_FIBERS, 2))

        # 각 섬유의 '진짜 최적점' (하드웨어만 아는 값) 미리 계산
        self.optimum = np.array([self._true_from_design(self.design[i], i)
                                 for i in range(N_FIBERS)])

    def _true_from_design(self, d, i):
        u = d - self.center
        a = self.M @ u          # 스케일+전단
        a = self.R @ a          # 회전
        r2 = a @ a              # 중심으로부터 거리²
        a = a + self.k_nl * r2 * a   # 핀쿠션(반경 방향 비선형)
        return self.center + a + self.t + self.jitter[i]

    # --- 인덱스 헬퍼 ---
    def corner_indices(self):
        """어파인 추정용 네 모서리 섬유 인덱스."""
        return [0, N_COLS - 1, (N_ROWS - 1) * N_COLS, N_ROWS * N_COLS - 1]

    def serpentine_order(self):
        """Stage 3용: 이웃끼리 연속되도록 지그재그 순서로 방문."""
        order = []
        for r in range(N_ROWS):
            cols = range(N_COLS) if r % 2 == 0 else range(N_COLS - 1, -1, -1)
            for c in cols:
                order.append(r * N_COLS + c)
        return order

    def hardware_for(self, i, seed=None):
        """섬유 i를 조사 중인 상태의 시뮬레이터 (포토다이오드가 이 섬유에 꽂힘)."""
        ox, oy = self.optimum[i]
        hw = SimulatedHardware(ox, oy, sigma=self.sigma,
                               seed=self.rng.integers(1 << 30) if seed is None else seed)
        hw.laser_on([1, 0, 0, 0, 0, 0])
        return hw


# --- 어파인 적합 (모서리 측정점 → 전체 예측) ---
def fit_affine(design_pts, true_pts):
    """
    design→true 어파인 변환 [X;Y] = A[x;y]+b 를 최소제곱으로 적합.
    반환: predict(design_pt or Nx2) -> 예측 true 위치.
    """
    D = np.asarray(design_pts, float)
    T = np.asarray(true_pts, float)
    M = np.column_stack([D[:, 0], D[:, 1], np.ones(len(D))])   # [x, y, 1]
    cx, _, _, _ = np.linalg.lstsq(M, T[:, 0], rcond=None)      # X' = a11 x + a12 y + b1
    cy, _, _, _ = np.linalg.lstsq(M, T[:, 1], rcond=None)      # Y' = a21 x + a22 y + b2

    def predict(pts):
        P = np.atleast_2d(np.asarray(pts, float))
        Mp = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
        out = np.column_stack([Mp @ cx, Mp @ cy])
        return out[0] if np.ndim(pts) == 1 else out

    return predict
