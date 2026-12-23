"""Module 2, séances 2.1 et 2.2 : crée les séries SIMULÉES du module (aucune valeur réelle).

serie_ar1_simulee.csv (séance 2.1)
    y_t = 0,7 y_(t-1) + e_t,  t = 1, ..., 300,  y_0 = 0 ; graine 2101.
serie_ar1_bruitee_simulee.csv (séance 2.2) : un signal AR(1) observé avec une erreur de mesure
    s_t = 0,9 s_(t-1) + e_t,  s_0 = 0,     y_t = s_t + 1,5 n_t ;  graine 2102 :
    les 300 premières normales donnent e_t, les 300 suivantes n_t.

Normales : e = (somme de 12 uniformes) - 6. Uniformes : générateur de Park et Miller, le même qu'aux
modules 0 et 1 : s <- 16807 s mod (2^31 - 1), u = s / (2^31 - 1), dix premières valeurs jetées.
Le même calcul en R (simuler_series.R) donne exactement les mêmes fichiers."""

M = 2147483647


class ParkMiller:
    def __init__(self, graine):
        self.s = graine
        for _ in range(10):
            self.uniforme()

    def uniforme(self):
        self.s = (16807 * self.s) % M
        return self.s / M

    def normale(self):
        return sum(self.uniforme() for _ in range(12)) - 6


def simuler_ar1(phi=0.7, n=300, graine=2101):
    g, y, prec = ParkMiller(graine), [], 0.0
    for _ in range(n):
        prec = phi * prec + g.normale()
        y.append(prec)
    return y


def simuler_ar1_bruitee(phi=0.9, bruit=1.5, n=300, graine=2102):
    g = ParkMiller(graine)
    e = [g.normale() for _ in range(n)]
    nb = [g.normale() for _ in range(n)]
    s, prec = [], 0.0
    for t in range(n):
        prec = phi * prec + e[t]
        s.append(prec)
    return [s[t] + bruit * nb[t] for t in range(n)], s


if __name__ == "__main__":
    y = simuler_ar1()
    with open("serie_ar1_simulee.csv", "w", encoding="utf-8") as f:
        f.write("t,y\n")
        for t, v in enumerate(y, start=1):
            f.write(f"{t},{v:.10f}\n")
    y, s = simuler_ar1_bruitee()
    with open("serie_ar1_bruitee_simulee.csv", "w", encoding="utf-8") as f:
        f.write("t,y,signal\n")
        for t in range(300):
            f.write(f"{t + 1},{y[t]:.10f},{s[t]:.10f}\n")
    print("serie_ar1_simulee.csv et serie_ar1_bruitee_simulee.csv : 300 valeurs simulées chacune")
