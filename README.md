# Fiber coupling search

레이저를 광섬유에 자동으로 정렬할 때, 어떤 순서로 훑어야 측정 횟수가 줄어드는지 비교한 시뮬레이션입니다. 2026년 7월 보스턴 해커톤의 팀 과제(광섬유 커플링 자동화)에서 출발했습니다.

| 경로 | 내용 |
|---|---|
| `notebooks/fiber_pattern_search_simulation.ipynb` | 탐지 패턴과 마무리 전략 조합 비교 |
| `prototype/search.py`, `search2.py` | 탐색 알고리즘 |
| `prototype/hardware.py` | 시뮬레이션과 실제 장비 연결을 바꿔 끼우는 층 |
| `prototype/run_demo.py`, `run_stages.py` | 벤치마크와 그래프 |

![요약](prototype/fig3_summary.png)

## 실행
```bash
pip install numpy matplotlib pandas
cd prototype && python run_demo.py
```

## 한계
그래프와 수치는 시뮬레이션 결과이며 실제 장비의 결과가 아닙니다. 현장 장비 코드와 측정 파일은 넣지 않았습니다.

## 발표자료
[docs/presentation.pdf](docs/presentation.pdf): 이름이 있는 표지와 공개하기 어려운 장은 뺐습니다.
