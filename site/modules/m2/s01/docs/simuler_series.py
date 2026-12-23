"""Module 2, séance 2.1 : crée serie_ar1_simulee.csv — une série SIMULÉE (aucune valeur réelle).

    y_t = 0,7 y_(t-1) + e_t,  t = 1, ..., 300,  y_0 = 0,
    e_t = (somme de 12 uniformes) - 6  (loi proche de N(0 ; 1)).

Les uniformes viennent du générateur de Park et Miller, le même qu'aux modules 0 et 1 :
s <- 16807 s mod (2^31 - 1), u = s / (2^31 - 1), graine 2101, dix premières valeurs jetées.
Le même calcul en R (simuler_series.R) donne exactement le même fichier."""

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


if __name__ == "__main__":
    y = simuler_ar1()
    with open("serie_ar1_simulee.csv", "w", encoding="utf-8") as f:
        f.write("t,y\n")
        for t, v in enumerate(y, start=1):
            f.write(f"{t},{v:.10f}\n")
    print("serie_ar1_simulee.csv : 300 valeurs simulées")
