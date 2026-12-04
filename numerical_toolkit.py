import sys
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

x = sp.symbols("x")


def make_function(expression):
    """
    Convert a string expression into:
    - symbolic expression
    - numerical function f(x)
    - derivative function f'(x)
    """
    try:
        expr = sp.sympify(expression)
        f = sp.lambdify(x, expr, "numpy")
        df = sp.lambdify(x, sp.diff(expr, x), "numpy")
        return expr, f, df
    except Exception:
        return None, None, None


def show_table(headers, rows):
    widths = [len(h) for h in headers]

    for row in rows:
        for i in range(len(row)):
            widths[i] = max(widths[i], len(str(row[i])))

    line = " | ".join(headers[i].ljust(widths[i]) for i in range(len(headers)))
    print(line)
    print("-" * len(line))

    for row in rows:
        print(" | ".join(str(row[i]).ljust(widths[i]) for i in range(len(row))))


def plot_graph(f, left, right, title="Graph", roots=None):
    xs = np.linspace(left, right, 400)
    ys = []

    for val in xs:
        try:
            y = f(val)
            if np.isfinite(y):
                ys.append(y)
            else:
                ys.append(np.nan)
        except Exception:
            ys.append(np.nan)

    plt.figure(figsize=(8, 4.5))
    plt.plot(xs, ys, label="f(x)")
    plt.axhline(0, color="black", linewidth=1)

    if roots:
        for r in roots:
            try:
                yr = f(r)
                plt.plot(r, yr, "ro")
                plt.text(r, yr, f"  {r:.6f}")
            except Exception:
                pass

    plt.grid(True)
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.show()


def bisection(f, a, b, tol=1e-6, max_iter=100):
    fa = f(a)
    fb = f(b)

    if abs(fa) < tol:
        return a, [[1, a, b, a, fa, 0.0]]
    if abs(fb) < tol:
        return b, [[1, a, b, b, fb, 0.0]]

    if fa * fb > 0:
        raise ValueError("Bisection needs opposite signs at a and b.")

    rows = []
    c_old = None

    for i in range(1, max_iter + 1):
        c = (a + b) / 2.0
        fc = f(c)

        if c_old is None:
            err = abs(b - a)
        else:
            err = abs(c - c_old)

        rows.append([i, round(a, 6), round(b, 6), round(c, 6), round(fc, 6), round(err, 6)])

        if abs(fc) < tol or err < tol:
            return c, rows

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

        c_old = c

    return c, rows


def newton_raphson(f, df, x0, tol=1e-6, max_iter=100):
    rows = []

    for i in range(1, max_iter + 1):
        fx = f(x0)
        dfx = df(x0)

        if abs(dfx) < 1e-12:
            raise ZeroDivisionError("Derivative is too small. Newton-Raphson cannot continue.")

        x1 = x0 - fx / dfx
        err = abs(x1 - x0)

        rows.append([i, round(x0, 6), round(fx, 6), round(dfx, 6), round(x1, 6), round(err, 6)])

        if abs(fx) < tol or err < tol:
            return x1, rows

        x0 = x1

    return x1, rows


def secant(f, x0, x1, tol=1e-6, max_iter=100):
    rows = []

    for i in range(1, max_iter + 1):
        f0 = f(x0)
        f1 = f(x1)
        den = f1 - f0

        if abs(den) < 1e-12:
            raise ZeroDivisionError("Secant method failed because denominator is zero.")

        x2 = x1 - f1 * (x1 - x0) / den
        err = abs(x2 - x1)

        rows.append([i, round(x0, 6), round(x1, 6), round(x2, 6), round(f1, 6), round(err, 6)])

        if abs(f(x2)) < tol or err < tol:
            return x2, rows

        x0, x1 = x1, x2

    return x2, rows


def trapezoidal(f, a, b, n):
    if n <= 0:
        raise ValueError("n must be greater than 0.")

    h = (b - a) / n
    xs = [a + i * h for i in range(n + 1)]
    ys = [f(val) for val in xs]

    total = 0.5 * ys[0] + 0.5 * ys[-1]
    for i in range(1, n):
        total += ys[i]

    result = h * total
    rows = [[i, round(xs[i], 6), round(ys[i], 6)] for i in range(n + 1)]
    return result, rows


def simpson_one_third(f, a, b, n):
    if n <= 0:
        raise ValueError("n must be greater than 0.")
    if n % 2 != 0:
        raise ValueError("Simpson's 1/3 rule requires even n.")

    h = (b - a) / n
    xs = [a + i * h for i in range(n + 1)]
    ys = [f(val) for val in xs]

    odd_sum = 0
    even_sum = 0

    for i in range(1, n):
        if i % 2 == 0:
            even_sum += ys[i]
        else:
            odd_sum += ys[i]

    result = (h / 3) * (ys[0] + ys[-1] + 4 * odd_sum + 2 * even_sum)
    rows = [[i, round(xs[i], 6), round(ys[i], 6)] for i in range(n + 1)]
    return result, rows


def simpson_three_eighth(f, a, b, n):
    if n <= 0:
        raise ValueError("n must be greater than 0.")
    if n % 3 != 0:
        raise ValueError("Simpson's 3/8 rule requires n to be a multiple of 3.")

    h = (b - a) / n
    xs = [a + i * h for i in range(n + 1)]
    ys = [f(val) for val in xs]

    sum_non_multiple = 0
    sum_multiple = 0

    for i in range(1, n):
        if i % 3 == 0:
            sum_multiple += ys[i]
        else:
            sum_non_multiple += ys[i]

    result = (3 * h / 8) * (ys[0] + ys[-1] + 3 * sum_non_multiple + 2 * sum_multiple)
    rows = [[i, round(xs[i], 6), round(ys[i], 6)] for i in range(n + 1)]
    return result, rows


def compare_integration_methods():
    print("\nCOMPARE INTEGRATION METHODS")
    expr = input("Enter f(x): ").strip()
    sym_expr, f, df = make_function(expr)

    if f is None:
        print("Invalid function.")
        return

    print(f"Function accepted: {sym_expr}")

    try:
        a = float(input("Enter lower limit a: "))
        b = float(input("Enter upper limit b: "))
        n1 = int(input("Enter n for Trapezoidal Rule: "))
        n2 = int(input("Enter n for Simpson 1/3 Rule (even): "))
        n3 = int(input("Enter n for Simpson 3/8 Rule (multiple of 3): "))

        t, _ = trapezoidal(f, a, b, n1)
        s13, _ = simpson_one_third(f, a, b, n2)
        s38, _ = simpson_three_eighth(f, a, b, n3)

        print("\nResults:")
        print(f"Trapezoidal Rule   = {t}")
        print(f"Simpson 1/3 Rule   = {s13}")
        print(f"Simpson 3/8 Rule   = {s38}")

        plot_graph(f, a, b, "Integration Methods Graph")

    except Exception as e:
        print("Error:", e)


def compare_root_methods_demo():
    print("\nCOMPARE ROOT METHODS DEMO")
    expr = input("Enter f(x): ").strip()
    sym_expr, f, df = make_function(expr)

    if f is None:
        print("Invalid function.")
        return

    print(f"Function accepted: {sym_expr}")

    try:
        a = float(input("Enter a for Bisection: "))
        b = float(input("Enter b for Bisection: "))
        x0 = float(input("Enter initial guess for Newton-Raphson: "))
        s0 = float(input("Enter first guess for Secant: "))
        s1 = float(input("Enter second guess for Secant: "))
        tol = float(input("Enter tolerance: "))
        max_iter = int(input("Enter max iterations: "))

        r1, _ = bisection(f, a, b, tol, max_iter)
        r2, _ = newton_raphson(f, df, x0, tol, max_iter)
        r3, _ = secant(f, s0, s1, tol, max_iter)

        print("\nRoot comparison:")
        print(f"Bisection Method     = {r1}")
        print(f"Newton-Raphson Method= {r2}")
        print(f"Secant Method        = {r3}")

        left = min(a, b, x0, s0, s1) - 2
        right = max(a, b, x0, s0, s1) + 2
        plot_graph(f, left, right, "Root Methods Graph", roots=[r1, r2, r3])

    except Exception as e:
        print("Error:", e)


def root_menu():
    print("\nROOT FINDING")
    expr = input("Enter f(x): ").strip()
    sym_expr, f, df = make_function(expr)

    if f is None:
        print("Invalid function.")
        return

    print(f"Function accepted: {sym_expr}")
    print("\n1. Bisection")
    print("2. Newton-Raphson")
    print("3. Secant")
    choice = input("Choose method: ").strip()

    try:
        tol = float(input("Enter tolerance (example 0.000001): "))
        max_iter = int(input("Enter max iterations: "))

        if choice == "1":
            a = float(input("Enter a: "))
            b = float(input("Enter b: "))
            root, rows = bisection(f, a, b, tol, max_iter)
            show_table(["Iter", "a", "b", "c", "f(c)", "Error"], rows)
            print(f"\nRoot = {root}")
            plot_graph(f, a, b, "Bisection Method Graph", roots=[root])

        elif choice == "2":
            x0 = float(input("Enter initial guess: "))
            root, rows = newton_raphson(f, df, x0, tol, max_iter)
            show_table(["Iter", "x0", "f(x0)", "f'(x0)", "x1", "Error"], rows)
            print(f"\nRoot = {root}")
            plot_graph(f, x0 - 5, x0 + 5, "Newton-Raphson Graph", roots=[root])

        elif choice == "3":
            x0 = float(input("Enter first guess: "))
            x1 = float(input("Enter second guess: "))
            root, rows = secant(f, x0, x1, tol, max_iter)
            show_table(["Iter", "x0", "x1", "x2", "f(x1)", "Error"], rows)
            print(f"\nRoot = {root}")
            plot_graph(f, min(x0, x1) - 5, max(x0, x1) + 5, "Secant Method Graph", roots=[root])

        else:
            print("Invalid choice.")

    except Exception as e:
        print("Error:", e)


def integration_menu():
    print("\nNUMERICAL INTEGRATION")
    expr = input("Enter f(x): ").strip()
    sym_expr, f, df = make_function(expr)

    if f is None:
        print("Invalid function.")
        return

    print(f"Function accepted: {sym_expr}")
    print("\n1. Trapezoidal Rule")
    print("2. Simpson 1/3 Rule")
    print("3. Simpson 3/8 Rule")
    choice = input("Choose method: ").strip()

    try:
        a = float(input("Enter lower limit a: "))
        b = float(input("Enter upper limit b: "))
        n = int(input("Enter number of subintervals n: "))

        if choice == "1":
            result, rows = trapezoidal(f, a, b, n)
            show_table(["i", "x_i", "f(x_i)"], rows)
            print(f"\nIntegral = {result}")
            plot_graph(f, a, b, "Trapezoidal Rule Graph")

        elif choice == "2":
            result, rows = simpson_one_third(f, a, b, n)
            show_table(["i", "x_i", "f(x_i)"], rows)
            print(f"\nIntegral = {result}")
            plot_graph(f, a, b, "Simpson 1/3 Rule Graph")

        elif choice == "3":
            result, rows = simpson_three_eighth(f, a, b, n)
            show_table(["i", "x_i", "f(x_i)"], rows)
            print(f"\nIntegral = {result}")
            plot_graph(f, a, b, "Simpson 3/8 Rule Graph")

        else:
            print("Invalid choice.")

    except Exception as e:
        print("Error:", e)


def main():
    while True:
        print("\n" + "=" * 45)
        print("NUMERICAL INTEGRATION AND ROOT FINDING TOOLKIT")
        print("=" * 45)
        print("1. Root Finding")
        print("2. Numerical Integration")
        print("3. Compare Integration Methods")
        print("4. Compare Root Methods Demo")
        print("5. Exit")

        choice = input("Enter your choice: ").strip()

        if choice == "1":
            root_menu()
        elif choice == "2":
            integration_menu()
        elif choice == "3":
            compare_integration_methods()
        elif choice == "4":
            compare_root_methods_demo()
        elif choice == "5":
            print("Exiting program.")
            break
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()