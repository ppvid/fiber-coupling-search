"""
run_stages.py — 3단계 전략의 단계별 기여도 측정 & 시각화

실행:  python run_stages.py

비교 구성:
    A. Grid scan (baseline)  : 섬유마다 전수 raster (Stage 없음)
    B. Stage 2 only          : raw 설계값에서 출발 (무신호 위험) — Stage 1의 필요성 입증
    C. Stage 1+2             : 어파인 예측 출발 + 국소 정밀조준
    D. Stage 1+2+3           : + Bias 순차전이 + 임계치 조기종료
"""

from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from field import FiberField, N_FIBERS, SIGMA, fit_affine
from search2 import Result
from pipeline import run_pipeline, stage1_affine
from hardware import SimulatedHardware


def grid_scan_all(field):
    """구성 A: 섬유마다 설계값 주변 전수 raster. (총측정, 효율) """
    total, effs = 0, np.zeros(N_FIBERS)
    half, step = 5500, 700                      # raw 설계값이 많이 어긋나 있어 넓게 훑어야 함
    xs = np.arange(-half, half + 1, step)
    for i in range(N_FIBERS):
        hw = field.hardware_for(i)
        best_v, best_p = -1, None
        cx, cy = field.design[i]
        for dy in xs:
            for dx in xs:
                v = hw.measure(cx + dx, cy + dy)
                if v > best_v:
                    best_v, best_p = v, (cx + dx, cy + dy)
        total += hw.n_measurements
        effs[i] = hw._true_coupling(*best_p)
    return total, effs


def main():
    field = FiberField()

    # --- 왜곡 규모 진단 ---
    raw_off = np.linalg.norm(field.optimum - field.design, axis=1)
    print("=" * 66)
    print(" 물리 왜곡 진단 (설계값 → 실제 최적점 거리, DAC)")
    print("-" * 66)
    print(f"  설계값에서 벗어난 거리:  평균 {raw_off.mean():.0f} / 최대 {raw_off.max():.0f}")
    print(f"  봉우리폭 σ={SIGMA} 기준:  평균 {raw_off.mean()/SIGMA:.1f}σ 어긋남 "
          f"→ {(raw_off > 2.5*SIGMA).sum()}/60개는 설계값에서 '무신호'(>2.5σ)")

    # Stage 1 예측 정확도(어파인이 4모서리로 56개를 얼마나 맞추나)
    predict, s1_meas, corners, _ = stage1_affine(field)
    pred_all = predict(field.design)
    pred_err = np.linalg.norm(pred_all - field.optimum, axis=1)
    print("-" * 66)
    print(f"  Stage 1 어파인 예측 오차: 평균 {pred_err.mean():.0f} / 최대 {pred_err.max():.0f} DAC "
          f"(= {pred_err.mean()/SIGMA:.2f}σ, 전부 신호권 진입)")

    # --- 구성별 실행 ---
    print("=" * 66)
    print(" 구성별 성능 (측정 횟수 = 수렴속도 / 커플링 효율 = 정확도)")
    print("-" * 66)
    print(f"{'구성':<26}{'총 측정':>12}{'평균 효율':>12}{'95%달성':>10}")
    print("-" * 66)

    results = {}
    gm, ge = grid_scan_all(field)
    results['A. Grid scan (baseline)'] = (gm, ge)

    for name, kw in [
        ('B. Stage 2 only',   dict(use_stage1=False, use_stage3=False)),
        ('C. Stage 1+2',      dict(use_stage1=True,  use_stage3=False)),
        ('D. Stage 1+2+3',    dict(use_stage1=True,  use_stage3=True)),
    ]:
        r = run_pipeline(field, **kw)
        results[name] = (r['total_meas'], r['effs'])

    for name, (m, e) in results.items():
        print(f"{name:<26}{m:>10.0f}회{e.mean()*100:>10.1f}%{(e>0.95).sum():>8}/60")
    print("=" * 66)

    dA = results['A. Grid scan (baseline)'][0]
    dD = results['D. Stage 1+2+3'][0]
    print(f"  ▶ 최종(D)이 baseline(A) 대비 측정 {dA/dD:.1f}배 감소 ({dA:.0f} → {dD:.0f}회)")
    cC = results['C. Stage 1+2'][0]
    print(f"  ▶ Stage 3(Bias전이+조기종료) 추가 효과: {cC:.0f} → {dD:.0f}회 "
          f"({(cC-dD)/cC*100:.0f}% 추가 절감)")
    print(f"  ▶ Stage 2 단독(B)은 무신호로 {(results['B. Stage 2 only'][1]<=0.5).sum()}/60개 정렬 실패 "
          f"→ Stage 1 필수임을 입증")

    make_plots(field, predict, results)
    print("\n그래프 저장: fig_s1_distortion.png, fig_s1_prediction.png, fig_stage_contrib.png")


def make_plots(field, predict, results):
    plt.rcParams.update({"font.size": 10})

    # [Fig 1] 왜곡 필드: 설계 격자 → 실제 최적점 (화살표)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    D, O = field.design, field.optimum
    ax.scatter(D[:, 0], D[:, 1], c="#bbb", s=25, label="Design grid (known)")
    ax.scatter(O[:, 0], O[:, 1], c="#2c7fb8", s=25, label="True optima (hidden)")
    for i in range(N_FIBERS):
        ax.annotate("", xy=O[i], xytext=D[i],
                    arrowprops=dict(arrowstyle="->", color="#f6a", lw=0.6, alpha=0.7))
    ci = field.corner_indices()
    ax.scatter(D[ci, 0], D[ci, 1], facecolors="none", edgecolors="red", s=120,
               linewidths=1.6, label="4 corners (Stage 1 probes)")
    ax.set_title("Physical distortion: affine + nonlinear + jitter")
    ax.set_xlabel("Galvo X (DAC)"); ax.set_ylabel("Galvo Y (DAC)")
    ax.legend(fontsize=8, loc="upper left"); ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig("fig_s1_distortion.png", dpi=130)

    # [Fig 2] Stage 1 예측 정확도: raw 설계오차 vs 어파인 예측오차
    fig, ax = plt.subplots(figsize=(6.5, 4))
    raw_err = np.linalg.norm(O - D, axis=1)
    pred_err = np.linalg.norm(predict(D) - O, axis=1)
    ax.hist(raw_err, bins=20, alpha=0.6, color="#bbb", label="Raw design error")
    ax.hist(pred_err, bins=20, alpha=0.8, color="#2c7fb8", label="After 4-corner affine")
    ax.axvline(2.5 * SIGMA, ls="--", color="red", lw=1, label="no-signal (2.5σ)")
    ax.set_title("Stage 1: 4 corners predict the other 56 fibers")
    ax.set_xlabel("Distance to true optimum (DAC)"); ax.set_ylabel("# fibers")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("fig_s1_prediction.png", dpi=130)

    # [Fig 3] 단계별 기여도: 총 측정 횟수 (로그축)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(results.keys())
    meas = [results[n][0] for n in names]
    effs = [results[n][1].mean() * 100 for n in names]
    colors = ["#bdbdbd", "#fb8072", "#80b1d3", "#2c7fb8"]
    bars = ax.bar(range(len(names)), meas, color=colors)
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.split(". ")[1] for n in names], rotation=12, ha="right")
    ax.set_ylabel("Total measurements (log, lower=faster)")
    ax.set_title("Contribution of each stage (60 fibers)")
    for b, m, e in zip(bars, meas, effs):
        ax.text(b.get_x() + b.get_width() / 2, m, f"{m:.0f}\n{e:.0f}%",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig("fig_stage_contrib.png", dpi=130)


if __name__ == "__main__":
    main()
