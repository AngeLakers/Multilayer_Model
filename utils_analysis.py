# ---------- 能量核对（无耗模式） ----------
import numpy as np

## 分析工具脚本 —— 能量守恒核对（无耗散情况）
def check_energy_conservation(S_tot, ZL, ZR):
    S11, S12, S21, S22 = S_tot
    return np.max(np.abs(np.abs(S11)**2 + (np.real(ZR)/np.real(ZL))*np.abs(S21)**2 - 1.0))

# ----------  极小值自动标注：反射自动找谷值，给出频率与半高宽----------

def find_minima(f, mag):
    # 简单相邻比较；可换成 scipy.signal.find_peaks(-mag)
    idx = (mag[1:-1] < mag[:-2]) & (mag[1:-1] < mag[2:])
    idx = np.where(idx)[0] + 1
    return f[idx], mag[idx]
