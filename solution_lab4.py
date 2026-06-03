# -*- coding: utf-8 -*-
"""
Лабораторная работа №4. Логистическая модель. Вариант 1.
Моделирование автоскейлинга облачного сервиса с учётом запаздывания
на основе уравнения Хатчинсона (логистический рост с запаздыванием):

    dN/dt = r * N(t) * (1 - N(t - tau) / K)

N(t) - число активных серверов (подов), K - требуемая ёмкость (демонд),
r - агрессивность автоскейлера, tau - задержка запуска нового пода (сек).
Критическое значение r*tau = pi/2: при превышении возникает "раскачка".
N ограничено сверху значением N_max (предел автоскейлера).
"""
import numpy as np
import matplotlib.pyplot as plt

N_MAX = 400.0   # верхний предел числа серверов (ограничение автоскейлера)

def simulate(r, tau, K, N0, T, dt=0.1, K_func=None):
    """Явный метод Эйлера для уравнения Хатчинсона с буфером запаздывания."""
    steps = int(T / dt)
    lag = int(round(tau / dt))
    N = np.full(steps + 1, float(N0))
    t = np.linspace(0, T, steps + 1)
    for i in range(steps):
        Kt = K_func(t[i]) if K_func else K
        N_lag = N[i - lag] if i - lag >= 0 else N0
        dN = r * N[i] * (1.0 - N_lag / Kt)
        N[i + 1] = min(max(N[i] + dN * dt, 0.0), N_MAX)
    return t, N

K = 100.0
N0 = 10.0
T = 800.0
crit = np.pi / 2
print("Критическое произведение r*tau = pi/2 = %.4f" % crit)

# ---- 1.2 Различные настройки и время задержки ----
scenarios = [
    ("устойчивый  (r=0.010, tau=30, r*tau=%.2f)"  % (0.010*30), 0.010, 30, 'tab:green'),
    ("колебания   (r=0.030, tau=60, r*tau=%.2f)"  % (0.030*60), 0.030, 60, 'tab:orange'),
    ("раскачка    (r=0.040, tau=120, r*tau=%.2f)" % (0.040*120), 0.040, 120, 'tab:red'),
]
plt.figure(figsize=(7.5, 5))
for label, r, tau, col in scenarios:
    t, N = simulate(r, tau, K, N0, T)
    plt.plot(t, N, color=col, label=label)
    print("%-48s -> N(T)=%.1f, max=%.1f" % (label, N[-1], N.max()))
plt.axhline(K, color='k', ls='--', lw=1, label='требуемая ёмкость K=100')
plt.xlabel('время t, с'); plt.ylabel('число серверов N(t)')
plt.title('Поведение системы при разных r и tau')
plt.legend(fontsize=8); plt.grid(True); plt.tight_layout()
plt.savefig('fig_l4_scenarios.png', dpi=150); plt.close()

# ---- влияние только задержки tau при фиксированном r ----
plt.figure(figsize=(7.5, 5))
r_fix = 0.025
for tau in [30, 60, 90, 120]:
    t, N = simulate(r_fix, tau, K, N0, T)
    plt.plot(t, N, label='tau=%d с  (r*tau=%.2f)' % (tau, r_fix*tau))
plt.axhline(K, color='k', ls='--', lw=1)
plt.xlabel('время t, с'); plt.ylabel('число серверов N(t)')
plt.title('Влияние задержки tau при r=%.3f' % r_fix)
plt.legend(fontsize=8); plt.grid(True); plt.tight_layout()
plt.savefig('fig_l4_delay.png', dpi=150); plt.close()

# ---- реакция на всплеск трафика (скачок спроса K) ----
def K_burst(t):
    return 60.0 if t < 200 else 120.0
plt.figure(figsize=(7.5, 5))
for label, r, tau, col in [("умеренный r=0.012", 0.012, 60, 'tab:green'),
                           ("агрессивный r=0.035", 0.035, 60, 'tab:red')]:
    t, N = simulate(r, tau, None, 55, 800, K_func=K_burst)
    plt.plot(t, N, color=col, label=label)
plt.step([0, 200, 800], [60, 120, 120], where='post', color='k', ls='--', lw=1, label='спрос K(t)')
plt.xlabel('время t, с'); plt.ylabel('число серверов N(t)')
plt.title('Реакция на всплеск трафика (tau=60 с)')
plt.legend(fontsize=8); plt.grid(True); plt.tight_layout()
plt.savefig('fig_l4_burst.png', dpi=150); plt.close()

# ---- 1.3 Подбор параметров: выход в устойчивое состояние за минимум шагов ----
def settling_time(t, N, K, band=0.02):
    idx = np.where(np.abs(N - K) / K > band)[0]
    return t[idx[-1]] if len(idx) else 0.0

tau0 = 60.0
print("\n1.3 Подбор r при tau=%g с (крит. r=%.4f):" % (tau0, crit / tau0))
scan = []
for r in np.arange(0.004, 0.0265, 0.002):
    t, N = simulate(r, tau0, K, N0, T)
    overshoot = max(0.0, N.max() - K)
    scan.append((r, settling_time(t, N, K), overshoot))
for r, ts, ov in scan:
    print("  r=%.3f r*tau=%.2f  t_уст=%.0f с  перерегул=%.1f" % (r, r * tau0, ts, ov))
best = min(scan, key=lambda s: s[1])
print("  Минимальное время выхода: r=%.3f, t_уст=%.0f с" % (best[0], best[1]))

plt.figure(figsize=(7.5, 5))
for r in [0.008, best[0], 0.024]:
    t, N = simulate(r, tau0, K, N0, T)
    plt.plot(t, N, label='r=%.3f (r*tau=%.2f), t_уст=%.0f с' % (r, r * tau0, settling_time(t, N, K)))
plt.axhline(K, color='k', ls='--', lw=1)
plt.xlabel('время t, с'); plt.ylabel('число серверов N(t)')
plt.title('Подбор r для быстрого выхода в устойчивое состояние')
plt.legend(fontsize=8); plt.grid(True); plt.tight_layout()
plt.savefig('fig_l4_tuning.png', dpi=150); plt.close()

# ---- 1.4 Эффект Олли ----
# dN/dt = r*N*(1 - N(t-tau)/K)*(N/A - 1); A - порог Олли (минимум серверов).
# Равновесия: N=0 (устойчиво), N=A (неустойчивый порог), N=K (устойчиво).
def simulate_allee(r, tau, K, A, N0, T, dt=0.02):
    steps = int(T / dt); lag = int(round(tau / dt))
    N = np.full(steps + 1, float(N0)); t = np.linspace(0, T, steps + 1)
    for i in range(steps):
        N_lag = N[i - lag] if i - lag >= 0 else N0
        dN = r * N[i] * (1.0 - N_lag / K) * (N[i] / A - 1.0)
        N[i + 1] = min(max(N[i] + dN * dt, 0.0), N_MAX)
    return t, N

A_thr = 20.0
plt.figure(figsize=(7.5, 5))
print("\n1.4 Эффект Олли, порог A=%g:" % A_thr)
for N0a, col in [(15, 'tab:red'), (25, 'tab:green'), (40, 'tab:blue')]:
    t, N = simulate_allee(0.010, 30, K, A_thr, N0a, 800)
    lab = 'ниже порога' if N0a < A_thr else 'выше порога'
    plt.plot(t, N, color=col, label='N0=%d (%s)' % (N0a, lab))
    print("  N0=%d -> N(T)=%.1f" % (N0a, N[-1]))
plt.axhline(K, color='k', ls='--', lw=1, label='ёмкость K=100')
plt.axhline(A_thr, color='gray', ls=':', lw=1.5, label='порог Олли A=20')
plt.xlabel('время t, с'); plt.ylabel('число серверов N(t)')
plt.title('Эффект Олли: восстановление или коллапс системы')
plt.legend(fontsize=8); plt.grid(True); plt.tight_layout()
plt.savefig('fig_l4_allee.png', dpi=150); plt.close()
print("Графики сохранены.")
