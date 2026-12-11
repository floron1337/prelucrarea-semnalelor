# %%
import matplotlib.pyplot as plt
import numpy as np
import csv

# %%
# ex1
# a) se masoara o data pe ora, deci Ts = 1h = 3600s, fs = 1/Ts = 1/3600 Hz
# b) avem 18288 din acest semnal masurat o data pe ora, fisierul acopera 18288 de ore <=> 762 de zile
# c) fs >= 2*fmax => fmax <= fs/2, deci fmax = 1/(2*3600) Hz = 1/7200 Hz

# %%
# d)
x = np.genfromtxt('./Train.csv', delimiter=',', skip_header=1, usecols=2)

N = len(x)
Fs = 1 / 3600
X = np.fft.fft(x)
X = np.abs(X) / N
X = X[:N // 2]

f = Fs*np.linspace(0,N//2,N//2)/N

plt.figure(figsize=(10, 4))
plt.plot(f, X)
plt.grid()
plt.savefig('./d.pdf')
plt.show()

# %%
# e)
print(f"Deoarece media semnalului este {np.mean(x):.2f}, se poate observa ca semnalul are o componenta continua, deci nu este centrat in jurul lui 0.")

x_c = x - np.mean(x)

X_c = np.fft.fft(x_c)
X_c = np.abs(X_c) / N
X_c = X_c[:N // 2]

# %%
# f)
idx = np.argsort(X_c)[::-1][:4]

for k in idx:
    fk = f[k]
    Tk_h = 1 / fk / 3600
    Tk_d = 1 / fk / 3600 / 24
    print(f'k = {k:5d} | |X| = {X_c[k]:.3e} | f = {fk:.3e} Hz | T = {Tk_h:.3f} h | T = {Tk_d:.3f} d')

# k =     1 | |X| = 6.685e+01 | f = 1.519e-08 Hz | T = 18286.000 h | T = 761.917 d => tendinta semnalului de a creste
# k =     2 | |X| = 3.522e+01 | f = 3.038e-08 Hz | T = 9143.000 h | T = 380.958 d => ciclul anual?
# k =   762 | |X| = 2.710e+01 | f = 1.158e-05 Hz | T = 23.997 h | T = 1.000 d => ciclul zilnic
# k =     3 | |X| = 2.522e+01 | f = 4.557e-08 Hz | T = 6095.333 h | T = 253.972 d

# %%
# g)
start = 24 * 500 # ziua 500
masini_pe_zi = zile = x[start:start + 24 * 30].reshape(30, 24).sum(axis=1)
plt.figure(figsize=(12, 4))
plt.plot(masini_pe_zi)
plt.grid(True)
plt.savefig('./g.pdf')
plt.show()

# %%
# h)
# Ca sa aflam data de inceput ne folosim de faptul ca traficul 
# depinde de calendar. 
#
# Intai facem media traficului pe fiecare ora din zi. 
# Minimul cade noaptea (pe la 3-5), deci de aici aflam la ce ora a 
# inceput masurarea. 
#
# Apoi facem media pe zilele saptamanii. 
# Cele 2 zile consecutive cu trafic mic sunt weekendul, 
# deci aflam ce zi era primul esantion.
#  
# Pentru data cautam zile lucratoare cu trafic foarte mic 
# (ex. Craciun, 1 ianuarie). 
# Daca o astfel de zi apare la esantionul n, data de start e 
# acea data minus n/24 zile. Mai putem folosi si trecerea la 
# ora de vara/iarna, care muta profilul zilnic cu o ora.

# Neajunsuri: anul exact nu poate fi aflat sigur, 
# pentru ca calendarul se repeta. 
# Trebuie sa stim tara (sarbatorile, ce zile sunt weekend). 
# Evenimentele neprevazute (accidente, lucrari) pot fi confundate 
# cu sarbatori, iar datele lipsa decaleaza tot.

# Acuratetea depinde de cat de mult zgomot e in semnal, 
# de cat de lunga e inregistrarea, de cate "repere" gasim si 
# de cat de corecte sunt presupunerile facute.

# %%
# i)
X_full = np.fft.fft(x)
freqs = np.fft.fftfreq(N, d=3600)

# perioade < 12 h sunt eliminate
fc = 1 / (12 * 3600)
X_full[np.abs(freqs) > fc] = 0

x_f = np.real(np.fft.ifft(X_full))

start = 24 * 500
L = 30 * 24
t = np.arange(L) / 24
plt.figure(figsize=(12, 4))
plt.plot(t, x[start:start + L], alpha=0.5, label='semnal brut')
plt.plot(t, x_f[start:start + L], linewidth=2, label='semnal filtrat')
plt.legend()
plt.grid(True)
plt.savefig('./i.pdf')
plt.show()