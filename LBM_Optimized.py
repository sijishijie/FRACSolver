import numpy as np

def compute_equilibrium_distribution(k, ex, ey, w, u, v, rho):
    eu = ex[k] * u + ey[k] * v
    feq = rho * w[k] * (1 + eu / cs2 + \
                        eu**2 / (2 * cs2**2) - \
                        (u**2 + v**2) / (2 * cs2)
                        )
    return feq

lx = 1
ly = 1
h = 0.01
dt = h
n = int(lx / h) + 1
px = np.zeros((n, n))
py = np.zeros((n, n))
n = px.shape[0]

for i in range(n):
    for j in range(n):
        px[i, j] = i * h
        py[i, j] = j * h

Kp = 8

alpha = np.arange(0, Kp + 1)
ex = np.zeros(Kp+1)
ey = np.zeros(Kp+1)
ex[1:5] = np.cos((alpha[1:5]-1)*np.pi/2)
ex[5:9] = np.sqrt(2) * np.cos((alpha[5:9]-5)*np.pi/2+np.pi/4)
ey[1:5] = np.sin((alpha[1:5]-1)*np.pi/2)
ey[5:9] = np.sqrt(2) * np.sin((alpha[5:9]-5)*np.pi/2+np.pi/4)
w = np.array([4/9, 1/9, 1/9, 1/9, 1/9, 1/36, 1/36, 1/36, 1/36])

Re = 100
U = 0.1
V = 0
Rho = 1

tau = 0.5 * (6 * U * lx / (Re * dt) + 1)
cs2 = 1 / 3

u = np.zeros_like(px)
v = np.zeros_like(px)
rho = np.zeros_like(px)
u_ = np.zeros_like(u)
v_ = np.zeros_like(v)
rho_ = np.zeros_like(rho)
P = np.zeros_like(rho)

# Setup lid boundary condition
u[:, -1] = U
v[:, -1] = V
rho[:, :] = Rho

# Compute equilibrium distribution function
feq0 = np.zeros((n, n))
feq1 = np.zeros((n, n))
feq2 = np.zeros((n, n))
feq3 = np.zeros((n, n))
feq4 = np.zeros((n, n))
feq5 = np.zeros((n, n))
feq6 = np.zeros((n, n))
feq7 = np.zeros((n, n))
feq8 = np.zeros((n, n))
k = 0
feq0 = compute_equilibrium_distribution(k, ex, ey, w, u, v, rho)
k = 1
feq1 = compute_equilibrium_distribution(k, ex, ey, w, u, v, rho)
k = 2
feq2 = compute_equilibrium_distribution(k, ex, ey, w, u, v, rho)
k = 3
feq3 = compute_equilibrium_distribution(k, ex, ey, w, u, v, rho)
k = 4
feq4 = compute_equilibrium_distribution(k, ex, ey, w, u, v, rho)
k = 5
feq5 = compute_equilibrium_distribution(k, ex, ey, w, u, v, rho)
k = 6
feq6 = compute_equilibrium_distribution(k, ex, ey, w, u, v, rho)
k = 7
feq7 = compute_equilibrium_distribution(k, ex, ey, w, u, v, rho)
k = 8
feq8 = compute_equilibrium_distribution(k, ex, ey, w, u, v, rho)

# Initial distribution function
f0 = feq0.copy()
f1 = feq1.copy()
f2 = feq2.copy()
f3 = feq3.copy()
f4 = feq4.copy()
f5 = feq5.copy()
f6 = feq6.copy()
f7 = feq7.copy()
f8 = feq8.copy()

ts = 100
t = 0.0

while t < ts:
    # reset new macroscopic variables every time step
    u_.fill(0.0)
    v_.fill(0.0)
    rho_.fill(0.0)
    P.fill(0.0)

    # Streaming + collision using SOURCE-node equilibrium (consistent with notes)
    # At interior lattices
    # alpha = 0
    f0[1:-1,1:-1] = f0[1:-1,1:-1] - 1 / tau * (f0[1:-1,1:-1] - feq0[1:-1,1:-1])
    # alpha = 1
    f1[1:-1,1:-1] = f1[:-2,1:-1] - 1 / tau * (f1[:-2,1:-1] - feq1[:-2,1:-1])
    # alpha = 2
    f2[1:-1,1:-1] = f2[1:-1,:-2] - 1 / tau * (f2[1:-1,:-2] - feq2[1:-1,:-2])
    # alpha = 3
    f3[1:-1,1:-1] = f3[2:,1:-1] - 1 / tau * (f3[2:,1:-1] - feq3[2:,1:-1])
    # alpha = 4
    f4[1:-1,1:-1] = f4[1:-1,2:] - 1 / tau * (f4[1:-1,2:] - feq4[1:-1,2:])
    # alpha = 5
    f5[1:-1,1:-1] = f5[:-2,:-2] - 1 / tau * (f5[:-2,:-2] - feq5[:-2,:-2])
    # alpha = 6
    f6[1:-1,1:-1] = f6[2:,:-2] - 1 / tau * (f6[2:,:-2] - feq6[2:,:-2])
    # alpha = 7
    f7[1:-1,1:-1] = f7[2:,2:] - 1 / tau * (f7[2:,2:] - feq7[2:,2:])
    # alpha = 8
    f8[1:-1,1:-1] = f8[:-2,2:] - 1 / tau * (f8[:-2,2:] - feq8[:-2,2:])
    # Boundaries
    # Top lid
    # i = 0...n, j = n-1
    j = n-1
    f0[:,j] = feq0[:,j]
    f1[:,j] = feq1[:,j]
    f2[:,j] = feq2[:,j]
    f3[:,j] = feq3[:,j]
    f4[:,j] = feq4[:,j]
    f5[:,j] = feq5[:,j]
    f6[:,j] = feq6[:,j]
    f7[:,j] = feq7[:,j]
    f8[:,j] = feq8[:,j]
    # Bottom wall
    # i = 1...n-1, j = 0
    j = 0
    # alpha = 0
    f0[1:-1,j] = f0[1:-1,j] - 1 / tau * (f0[1:-1,j] - feq0[1:-1,j])
    # alpha = 1
    f1[1:-1,j] = f1[:-2,j] - 1 / tau * (f1[:-2,j] - feq1[:-2,j])
    # alpha = 3
    f3[1:-1,j] = f3[2:,j] - 1 / tau * (f3[2:,j] - feq3[2:,j])
    # alpha = 4
    f4[1:-1,j] = f4[1:-1,j+1] - 1 / tau * (f4[1:-1,j+1] - feq4[1:-1,j+1])
    # alpha = 7
    f7[1:-1,j] = f7[2:,j+1] - 1 / tau * (f7[2:,j+1] - feq7[2:,j+1])
    # alpha = 8
    f8[1:-1,j] = f8[:-2,j+1] - 1 / tau * (f8[:-2,j+1] - feq8[:-2,j+1])
    # alpha = 2
    f2[1:-1,j] = f4[1:-1,j]
    # alpha = 5
    f5[1:-1,j] = f7[1:-1,j]
    # alpha = 6
    f6[1:-1,j] = f8[1:-1,j]
    # Left wall
    # i = 0, j = 1..n-2
    i = 0
    # alpha = 0
    f0[i,1:-1] = f0[i,1:-1] - 1 / tau * (f0[i,1:-1] - feq0[i,1:-1])
    # alpha = 2
    f2[i,1:-1] = f2[i,:-2] - 1 / tau * (f2[i,:-2] - feq2[i,:-2])
    # alpha = 3
    f3[i,1:-1] = f3[i+1,1:-1] - 1 / tau * (f3[i+1,1:-1] - feq3[i+1,1:-1])
    # alpha = 4
    f4[i,1:-1] = f4[i,2:] - 1 / tau * (f4[i,2:] - feq4[i,2:])
    # alpha = 6
    f6[i,1:-1] = f6[i+1,:-2] - 1 / tau * (f6[i+1,:-2] - feq6[i+1,:-2])
    # alpha = 7
    f7[i,1:-1] = f7[i+1,2:] - 1 / tau * (f7[i+1,2:] - feq7[i+1,2:])
    # alpha = 1
    f1[i,1:-1] = f3[i,1:-1]
    # alpha = 5
    f5[i,1:-1] = f7[i,1:-1]
    # alpha = 8
    f8[i,1:-1] = f6[i,1:-1]
    # Right wall
    # i = n-1, j = 1...n-2
    i = n-1
    f0[i,1:-1] = f0[i,1:-1] - 1 / tau * (f0[i,1:-1] - feq0[i,1:-1])
    # alpha = 1
    f1[i,1:-1] = f1[i-1,1:-1] - 1 / tau * (f1[i-1,1:-1] - feq1[i-1,1:-1])
    # alpha = 2
    f2[i,1:-1] = f2[i,:-2] - 1 / tau * (f2[i,:-2] - feq2[i,:-2])
    # alpha = 4
    f4[i,1:-1] = f4[i,2:] - 1 / tau * (f4[i,2:] - feq4[i,2:])
    # alpha = 5
    f5[i,1:-1] = f5[i-1,:-2] - 1 / tau * (f5[i-1,:-2] - feq5[i-1,:-2])
    # alpha = 8
    f8[i,1:-1] = f8[i-1,2:] - 1 / tau * (f8[i-1,2:] - feq8[i-1,2:])
    # alpha = 3
    f3[i,1:-1] = f1[i,1:-1]
    # alpha = 6
    f6[i,1:-1] = f8[i,1:-1]
    # alpha = 7
    f7[i,1:-1] = f5[i,1:-1]
    # Bottom left corner
    i, j = 0, 0
    # alpha = 0
    f0[i,j] = f0[i,j] - 1 / tau * (f0[i,j] - feq0[i,j])
    # alpha = 3
    f3[i,j] = f3[i+1,j] - 1 / tau * (f3[i+1,j] - feq3[i+1,j])
    # alpha = 4
    f4[i,j] = f4[i,j+1] - 1 / tau * (f4[i,j+1] - feq4[i,j+1])
    # alpha = 7
    f7[i,j] = f7[i+1,j+1] - 1 / tau * (f7[i+1,j+1] - feq7[i+1,j+1])
    # alpha = 1
    f1[i,j] = f3[i,j]
    # alpha = 2
    f2[i,j] = f4[i,j]
    # alpha = 5
    f5[i,j] = f7[i,j]
    # alpha = 6
    f6[i,j] = feq6[i,j]
    # alpha = 8
    f8[i,j] = feq8[i,j]
    # Bottom right corner
    i, j = n - 1, 0
    # alpha = 0
    f0[i,j] = f0[i,j] - 1 / tau * (f0[i,j] - feq0[i,j])
    # alpha = 1
    f1[i,j] = f1[i-1,j] - 1 / tau * (f1[i-1,j] - feq1[i-1,j])
    # alpha = 4
    f4[i,j] = f4[i,j+1] - 1 / tau * (f4[i,j+1] - feq4[i,j+1])
    # alpha = 8
    f8[i,j] = f8[i-1,j+1] - 1 / tau * (f8[i-1,j+1] - feq8[i-1,j+1])
    # alpha = 2
    f2[i,j] = f4[i,j]
    # alpha = 3
    f3[i,j] = f1[i,j]
    # alpha = 6
    f6[i,j] = f8[i,j]
    # alpha = 5
    f5[i,j] = feq5[i,j]
    # alpha = 7
    f7[i,j] = feq7[i,j]
    
    # Compute macroscopic variables
    rho_ = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8
    u_ = (f0 * ex[0] + f1 * ex[1] + f2 * ex[2] + f3 * ex[3] + f4 * ex[4] + f5 * ex[5] + f6 * ex[6] + f7 * ex[7] + f8 * ex[8]) / rho_
    v_ = (f0 * ey[0] + f1 * ey[1] + f2 * ey[2] + f3 * ey[3] + f4 * ey[4] + f5 * ey[5] + f6 * ey[6] + f7 * ey[7] + f8 * ey[8]) / rho_
    P = rho * cs2
    # enforce lid macro variables
    u_[:, -1] = U
    v_[:, -1] = V
    rho_[:, -1] = Rho
    P[:, -1] = rho_[:, -1]  * cs2

    den = np.sum(np.sqrt(u[:, :-1]**2 + v[:, :-1]**2)) + 1e-14
    num = np.sum(np.sqrt((u[:, :-1] - u_[:, :-1])**2 + (v[:, :-1] - v_[:, :-1])**2))
    error = num / den

    # Update equilibrium
    k = 0
    feq0 = compute_equilibrium_distribution(k, ex, ey, w, u_, v_, rho_)
    k = 1
    feq1 = compute_equilibrium_distribution(k, ex, ey, w, u_, v_, rho_)
    k = 2
    feq2 = compute_equilibrium_distribution(k, ex, ey, w, u_, v_, rho_)
    k = 3
    feq3 = compute_equilibrium_distribution(k, ex, ey, w, u_, v_, rho_)
    k = 4
    feq4 = compute_equilibrium_distribution(k, ex, ey, w, u_, v_, rho_)
    k = 5
    feq5 = compute_equilibrium_distribution(k, ex, ey, w, u_, v_, rho_)
    k = 6
    feq6 = compute_equilibrium_distribution(k, ex, ey, w, u_, v_, rho_)
    k = 7
    feq7 = compute_equilibrium_distribution(k, ex, ey, w, u_, v_, rho_)
    k = 8
    feq8 = compute_equilibrium_distribution(k, ex, ey, w, u_, v_, rho_)

    print(f"error, e = {error}")

    # update state for next step
    u = u_.copy()
    v = v_.copy()
    rho = rho_.copy()
    
    if np.isnan(error) or np.isnan(rho_).any() or np.isnan(u_).any() or np.isnan(v_).any():
        print("NaN detected, terminating simulation")
        break

    if error < 1e-6:
        print("Convergence achieved, terminating simulation")
        break
    t = t + dt
#%%
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "lines.linewidth": 1.8,
})

plt.style.use('ggplot')

unorm = u / U
vnorm = v / U

mid = n // 2
xmidline = px[:,mid]
vxmidline = vnorm[:,mid]

ymidline = py[mid,:]
uymidline = unorm[mid,:]

fig, ax = plt.subplots(figsize=(6,4))
ax.plot(xmidline, vxmidline)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$v$")
ax.set_title(r"$v(x=0.5)$")

fig1, ax1 = plt.subplots(figsize=(6,4))
ax1.plot(uymidline, ymidline)
ax1.set_xlabel(r"$u$")
ax1.set_ylabel(r"$u$")
ax1.set_title(r"$u(y=0.5)$")

plt.show()