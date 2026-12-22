"""
run_demo.py — 60개 광섬유 커플링 최적화 시뮬레이션 & 성능 평가

실행:  (.venv 활성화 후)  python run_demo.py

하는 일:
    1) 60개 섬유(6x10 격자)의 '진짜 최적 갈보 위치'를 무작위 오차와 함께 생성
    2) 각 섬유마다 (a) baseline grid scan (b) 적응형 find_galvo_max 로 최적점 탐색
    3) 두 방식의 '측정 횟수(수렴 속도)' 와 '커플링 정확도' 비교
    4) 결과 그래프 3종을 PNG 로 저장  (발표 자료용)
"""

from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 창 없이 파일로 저장
import matplotlib.pyplot as plt

from hardware import SimulatedHardware, ADC_MAX
from search import grid_scan, find_galvo_max

RNG = np.random.default_rng(7)

# --- 60개 섬유 배치: 6x10 격자, 갈보 DAC 공간에 규칙적으로 + 제작오차(무작위 offset) ---
N_ROWS, N_COLS = 6, 10
N_FIBERS = N_ROWS * N_COLS
X0, Y0, PITCH = 12000, 12000, 5000        # 시작점, 섬유 간격 (DAC 단위)
MISALIGN = 900                            # 설계값 대비 실제 최적점 오차(㎛->DAC 상당)
SIGMA = 800                               # 커플링 봉우리 폭

def fiber_layout():
    nominal, optimal = [], []
    for r in range(N_ROWS):
        for c in range(N_COLS):
            nx, ny = X0 + c * PITCH, Y0 + r * PITCH          # 설계상 위치(알고리즘이 아는 값)
            ox = nx + RNG.normal(0, MISALIGN)                # 실제 최적점(하드웨어만 앎)
            oy = ny + RNG.normal(0, MISALIGN)
            nominal.append((nx, ny)); optimal.append((ox, oy))
    return nominal, optimal


def evaluate(res, sim):
    """찾은 위치의 '진짜 커플링 효율'(노이즈 제거) 로 정확도 평가 -> 100% 가 완벽 정렬."""
    x, y = res.best_xy
    eff = sim._true_coupling(x, y)            # ground-truth 효율 0..1
    err_dist = np.hypot(x - sim.opt_x, y - sim.opt_y)
    return eff, err_dist


def main():
    nominal, optimal = fiber_layout()

    grid_meas, grid_eff = [], []
    adap_meas, adap_eff, adap_err = [], [], []
    demo_traj = None

    for i in range(N_FIBERS):
        ox, oy = optimal[i]

        # (a) baseline: 설계값 주변 ±2400 을 300 간격으로 raster (17x17=289 측정)
        sim_g = SimulatedHardware(ox, oy, sigma=SIGMA, seed=1000 + i)
        sim_g.laser_on([1, 0, 0, 0, 0, 0])
        rg = grid_scan(sim_g, center=nominal[i], half_range=2400, step=300)
        eff_g, _ = evaluate(rg, sim_g)
        grid_meas.append(rg.n_measurements); grid_eff.append(eff_g)

        # (b) 적응형: 설계값에서 출발
        sim_a = SimulatedHardware(ox, oy, sigma=SIGMA, seed=1000 + i)
        sim_a.laser_on([1, 0, 0, 0, 0, 0])
        ra = find_galvo_max(sim_a, start=nominal[i])
        eff_a, err_a = evaluate(ra, sim_a)
        adap_meas.append(ra.n_measurements); adap_eff.append(eff_a); adap_err.append(err_a)

        if i == 0:
            demo_traj = (ra, ox, oy)

    grid_meas, grid_eff = np.array(grid_meas), np.array(grid_eff)
    adap_meas, adap_eff, adap_err = np.array(adap_meas), np.array(adap_eff), np.array(adap_err)

    # ---------------- 콘솔 요약 ----------------
    print("=" * 62)
    print(" 60-섬유 갈보 커플링 최적화 — 성능 평가")
    print("=" * 62)
    print(f"{'방식':<18}{'평균 측정횟수':>14}{'평균 커플링효율':>16}")
    print("-" * 62)
    print(f"{'Grid scan (기준)':<18}{grid_meas.mean():>12.0f}회{grid_eff.mean()*100:>14.2f}%")
    print(f"{'적응형(우리)':<18}{adap_meas.mean():>12.1f}회{adap_eff.mean()*100:>14.2f}%")
    print("-" * 62)
    speedup = grid_meas.mean() / adap_meas.mean()
    print(f"  ▶ 측정 횟수 {speedup:.1f}배 감소  ({grid_meas.mean():.0f} → {adap_meas.mean():.1f}회)")
    print(f"  ▶ 적응형 커플링효율: 최소 {adap_eff.min()*100:.1f}% / 평균 {adap_eff.mean()*100:.2f}%")
    print(f"  ▶ 평균 정렬 오차: {adap_err.mean():.0f} DAC (봉우리폭 σ={SIGMA} 대비 {adap_err.mean()/SIGMA:.2f}σ)")
    print(f"  ▶ 60개 섬유 전부 {(adap_eff>0.95).sum()}/60 개가 95% 이상 커플링 달성")
    print("=" * 62)

    # ---------------- 그래프 ----------------
    plt.rcParams.update({"font.size": 10})

    # [Fig 1] Coupling landscape + search path (fiber #0)  — 영어(영어권 심사용)
    ra, ox, oy = demo_traj
    fig, ax = plt.subplots(figsize=(6, 5))
    gx = np.linspace(ox - 3000, ox + 3000, 200)
    gy = np.linspace(oy - 3000, oy + 3000, 200)
    GX, GY = np.meshgrid(gx, gy)
    Z = np.exp(-((GX - ox) ** 2 + (GY - oy) ** 2) / (2 * SIGMA ** 2))
    im = ax.contourf(GX, GY, Z, levels=20, cmap="viridis")
    tx = [t[0] for t in ra.trajectory]; ty = [t[1] for t in ra.trajectory]
    ax.plot(tx, ty, "-o", color="white", ms=3, lw=1, alpha=0.8, label="Search path")
    ax.plot(tx[0], ty[0], "s", color="orange", ms=10, label="Start (design)")
    ax.plot(ox, oy, "*", color="red", ms=18, label="True optimum")
    ax.set_title(f"Coupling Landscape + Search Path  ({ra.n_measurements} measurements)")
    ax.set_xlabel("Galvo X (DAC)"); ax.set_ylabel("Galvo Y (DAC)")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, label="Coupling efficiency")
    fig.tight_layout(); fig.savefig("fig1_landscape_path.png", dpi=130)

    # [Fig 2] Convergence curve (fiber #0): measurement index vs best-so-far
    fig, ax = plt.subplots(figsize=(6, 4))
    best_so_far = np.maximum.accumulate([t[2] for t in ra.trajectory])
    ax.plot(np.arange(1, len(best_so_far) + 1), best_so_far, "-o", ms=3, color="#2c7fb8")
    ax.axhline(ADC_MAX, ls="--", color="gray", lw=1, label="ADC max (ideal)")
    ax.set_title("Convergence: reaches optimal coupling in few measurements")
    ax.set_xlabel("Measurement #"); ax.set_ylabel("Best photodiode reading (ADC)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig("fig2_convergence.png", dpi=130)

    # [Fig 3] 60-fiber summary: measurement count + coupling efficiency distribution
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.bar(["Grid scan\n(baseline)", "Adaptive\n(ours)"], [grid_meas.mean(), adap_meas.mean()],
           color=["#bdbdbd", "#2c7fb8"])
    a1.set_ylabel("Avg. measurements (lower = faster)")
    a1.set_title(f"Convergence speed: {speedup:.1f}x faster")
    for i, v in enumerate([grid_meas.mean(), adap_meas.mean()]):
        a1.text(i, v, f"{v:.0f}", ha="center", va="bottom")
    a2.hist(adap_eff * 100, bins=np.linspace(90, 100, 21), color="#41b6c4", edgecolor="white")
    a2.axvline(95, ls="--", color="red", label="95% threshold")
    a2.set_xlabel("Achieved coupling efficiency (%)"); a2.set_ylabel("# fibers")
    a2.set_title(f"60-fiber accuracy (mean {adap_eff.mean()*100:.1f}%)")
    a2.legend()
    fig.tight_layout(); fig.savefig("fig3_summary.png", dpi=130)

    print("\n그래프 저장됨: fig1_landscape_path.png, fig2_convergence.png, fig3_summary.png")


if __name__ == "__main__":
    main()
