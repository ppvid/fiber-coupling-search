"""
hardware.py — 하드웨어 추상화 계층 (Hardware Abstraction Layer)

핵심 아이디어:
    탐색 알고리즘은 "갈보를 (Vx,Vy)로 옮기고 → 포토다이오드 값을 읽는다" 라는
    두 동작만 필요로 한다. 그 두 동작을 인터페이스로 추상화해두면,
    - 지금은 SimulatedHardware(가짜 물리) 로 알고리즘을 개발/검증하고
    - 해커톤 당일엔 SerialHardware(진짜 아두이노) 로 '한 클래스만' 갈아끼우면 된다.

제공받은 MATLAB/Arduino 예시와 1:1로 대응:
    set_galvo_xy_raw(Vx,Vy)        ~  DTDx_SetGalvoXYRaw  ('r' + 16bit X + 16bit Y)
    read_calibration_photodiode()  ~  'p' -> analogRead(calSens)
    laser_on(state)                ~  DTDx_laseron        ('L' + 6 bytes)
"""

from __future__ import annotations
import numpy as np

# 갈보는 16-bit DAC 두 채널로 제어됨 (제공 코드의 uint16 Vx, Vy)
GALVO_MIN = 0
GALVO_MAX = 65535
# 아두이노 analogRead 는 10-bit ADC -> 0..1023
ADC_MAX = 1023


class HardwareInterface:
    """탐색 알고리즘이 의존하는 최소 인터페이스."""

    def laser_on(self, state):
        raise NotImplementedError

    def set_galvo_xy_raw(self, Vx: int, Vy: int):
        raise NotImplementedError

    def read_calibration_photodiode(self) -> int:
        raise NotImplementedError

    # 편의 함수: 갈보 이동 + 측정을 한 번에 (= 하드웨어 1회 '측정 비용')
    def measure(self, Vx: int, Vy: int) -> int:
        self.set_galvo_xy_raw(int(round(Vx)), int(round(Vy)))
        return self.read_calibration_photodiode()


class SimulatedHardware(HardwareInterface):
    """
    커플링 물리를 흉내내는 가짜 하드웨어.

    물리 모델:
        - 조사 중인 광섬유 1개의 '최적 갈보 위치' (opt_x, opt_y) 근처에서만 빛이 커플링됨.
        - 커플링 효율 = 2D 가우시안 (빔 스팟이 섬유 코어에 겹치는 정도).
        - 포토다이오드 값 = 커플링효율*레이저세기 를 ADC(0..1023) 로 스케일 + 노이즈 + 암전류.
        - 실제 하드웨어처럼 '측정 1회'마다 카운터 증가 -> 알고리즘의 측정 횟수를 셀 수 있음.
    """

    def __init__(self, opt_x, opt_y, sigma=800.0,
                 amplitude=950.0, dark=20.0, noise_std=4.0, seed=None):
        self.opt_x = float(opt_x)          # 이 섬유의 진짜 최적 갈보 X (알고리즘은 모름)
        self.opt_y = float(opt_y)
        self.sigma = float(sigma)          # 커플링 봉우리 폭 (DAC 단위)
        self.amplitude = float(amplitude)  # 완벽 정렬 시 기대 ADC 값
        self.dark = float(dark)            # 암전류 offset
        self.noise_std = float(noise_std)  # 측정 잡음
        self.rng = np.random.default_rng(seed)
        self.laser_state = [0] * 6
        self.n_measurements = 0            # 하드웨어 측정 횟수(비용) 카운터

    def laser_on(self, state):
        self.laser_state = list(state)

    def set_galvo_xy_raw(self, Vx, Vy):
        # 실제 하드웨어에선 시리얼로 명령 전송. 여기선 상태만 기억.
        self._Vx = int(np.clip(Vx, GALVO_MIN, GALVO_MAX))
        self._Vy = int(np.clip(Vy, GALVO_MIN, GALVO_MAX))

    def _true_coupling(self, Vx, Vy):
        """노이즈 없는 이상적 커플링 효율 (0..1). 벤치마크 정확도 평가용 ground-truth."""
        r2 = (Vx - self.opt_x) ** 2 + (Vy - self.opt_y) ** 2
        return np.exp(-r2 / (2.0 * self.sigma ** 2))

    def read_calibration_photodiode(self):
        self.n_measurements += 1
        signal = self.amplitude * self._true_coupling(self._Vx, self._Vy)
        val = signal + self.dark + self.rng.normal(0.0, self.noise_std)
        return int(np.clip(round(val), 0, ADC_MAX))


class SerialHardware(HardwareInterface):
    """
    해커톤 당일용 실물 하드웨어 어댑터 (뼈대).
    pyserial 로 아두이노 UNO(갈보) / MEGA(레이저) 에 연결.
    제공받은 프로토콜을 그대로 구현하면 위 Simulated 와 완전히 호환된다.
    """

    def __init__(self, galvo_port='COM4', source_port='COM6', baud=250000):
        import serial  # pip install pyserial  (당일 설치)
        self.uno = serial.Serial(galvo_port, baud, timeout=1)   # 갈보 + 포토다이오드
        self.mega = serial.Serial(source_port, baud, timeout=1)  # 레이저

    def laser_on(self, state):
        self.mega.write(b'L')
        for s in state:
            self.mega.write(bytes([int(s)]))

    def set_galvo_xy_raw(self, Vx, Vy):
        self.uno.write(b'r')
        # 제공 Arduino 코드는 little-endian(LSB first) 로 읽음: buf[1]<<8 | buf[0]
        self.uno.write(bytes([Vx & 0xFF, (Vx >> 8) & 0xFF]))
        self.uno.write(bytes([Vy & 0xFF, (Vy >> 8) & 0xFF]))

    def read_calibration_photodiode(self):
        self.uno.reset_input_buffer()
        self.uno.write(b'p')
        line = self.uno.readline().decode(errors='ignore').strip()
        return int(line) if line else 0
