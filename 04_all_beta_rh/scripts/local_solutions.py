"""The local solutions of the large-lambda problem: det K_c = 1, the connection formulas behind its jumps,
the coefficient K_1 of its expansion, the determinant and the expansion of K_c^- at -i, and holomorphy of M0 (P0)^{-1}."""
import mpmath as mp
mp.mp.dps = 40


def K(c, zeta):
    """K_c(zeta) on arg zeta = -pi/2, where xi = e^{i pi} zeta."""
    s, xi = mp.exp(-2j * mp.pi * c), -zeta
    k1 = -2j * mp.pi * mp.exp(-1j * mp.pi * c) * mp.rgamma(-c)**2 / (1 - s)**2
    k2 = mp.gamma(1 - c)**2 * (1 - s)**2 * mp.exp(1j * mp.pi * (c - 1)) / (-2j * mp.pi)
    U = mp.hyperu
    return (mp.matrix([[zeta**(-c) * U(-c, 1, zeta), k1 * xi**c * U(1 + c, 1, xi)],
                       [k2 * zeta**(-c) * U(1 - c, 1, zeta), xi**c * U(c, 1, xi)]]), k1, k2, s)


def K_minus(c, zeta):
    """K_c^-(zeta) on arg zeta = -pi/2."""
    s, xi = mp.exp(-2j * mp.pi * c), -zeta
    k1 = 2j * mp.pi * mp.exp(-1j * mp.pi * c) * mp.rgamma(c)**2 / (1 - s)**2
    k2 = mp.gamma(1 + c)**2 * (1 - s)**2 * mp.exp(1j * mp.pi * (c + 1)) / (2j * mp.pi)
    U = mp.hyperu
    return (mp.matrix([[zeta**c * U(c, 1, zeta), k1 * xi**(-c) * U(1 - c, 1, xi)],
                       [k2 * zeta**c * U(1 + c, 1, zeta), xi**(-c) * U(-c, 1, xi)]]), k1, k2)


def turned(a, zeta):
    """U(a, 1, zeta e^{2 pi i})."""
    return mp.hyperu(a, 1, zeta) - 2j * mp.pi * mp.hyp1f1(a, 1, zeta) * mp.rgamma(a)


for c in (mp.mpf("0.3"), mp.mpc("-0.47", "0.2")):
    zeta = mp.mpc(0, "-1.7")
    M, k1, k2, s = K(c, zeta)
    det = abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0] - 1)
    xi = -zeta
    rows = []
    for a, rhs in ((-c, k1 * mp.exp(zeta) * mp.hyperu(1 + c, 1, xi)),
                   (1 - c, mp.exp(zeta) * mp.hyperu(c, 1, xi) / k2)):
        lhs = (mp.hyperu(a, 1, zeta) - s * turned(a, zeta)) / (1 - s)**2
        rows.append(abs(lhs - rhs) / abs(rhs))
    K1 = mp.matrix([[-c**2, -k1], [k2, c**2]])
    errs = []
    for R in (200, 400):
        z = mp.mpc(0, -R)
        D = (K(c, z)[0] - mp.eye(2)) * z - K1
        errs.append(max(abs(D[i, j]) for i in range(2) for j in range(2)))
    print(f"c={mp.nstr(c, 3)}: det {mp.nstr(det, 3)} | connection rows {mp.nstr(rows[0], 3)}, {mp.nstr(rows[1], 3)}"
          f" | |zeta(K-1)-K1| at 200, 400: {mp.nstr(errs[0], 3)}, {mp.nstr(errs[1], 3)}")


for c in (mp.mpf("0.3"), mp.mpc("-0.47", "0.2")):
    M, k1, k2 = K_minus(c, mp.mpc(0, "-1.7"))
    det = abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0] - 1)
    errs = []
    for sign in (1, -1):  # the control has the wrong sign of k_2^-
        K1, z = mp.matrix([[-c**2, -k1], [sign * k2, c**2]]), mp.mpc(0, -400)
        D = (K_minus(c, z)[0] - mp.eye(2)) * z - K1
        errs.append(max(abs(D[i, j]) for i in range(2) for j in range(2)))
    print(f"K^-, c={mp.nstr(c, 3)}: det {mp.nstr(det, 3)} | |zeta(K-1)-K1| at 400: {mp.nstr(errs[0], 3)}, control {mp.nstr(errs[1], 3)}")


def E(i, j):
    m = mp.zeros(3); m[i, j] = 1; return m


# block (R_j, v_j, R_{j+1}) = (0, 1, 2); phi has the residue a and a regular part
a, b = mp.mpc("0.7", "0.4"), mp.mpc("-0.2", "1.1")
for name, pole, P0 in (("at i", 1j, lambda z: mp.eye(3) + (a / (z - 1j) + mp.cos(z)) * E(1, 0)),
                       ("at -i", -1j, lambda z: mp.eye(3) + (b / (z + 1j) + mp.sin(z)) * E(2, 1))):
    M0 = lambda z: mp.eye(3) + a / (z - 1j) * E(1, 0) + b / (z + 1j) * E(2, 1) + a * b / (2j * (z - 1j)) * E(2, 0)
    size = [max(abs(x) for x in M0(pole + h) * P0(pole + h)**-1) for h in (mp.mpf("1e-6"), mp.mpf("1e-12"))]
    print(f"M0 P0^-1 {name}: size at distance 1e-6, 1e-12: {mp.nstr(size[0], 6)}, {mp.nstr(size[1], 6)}")
