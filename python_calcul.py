def sqrt_newton(x, iterations=30):
    """Square root using Newton's method (no math library)."""
    if x < 0:
        raise ValueError("sqrt undefined for negative numbers")
    if x == 0:
        return 0.0
    guess = x if x >= 1 else 1.0
    for _ in range(iterations):
        guess = 0.5 * (guess + x / guess)
    return guess

def mean(values):
    total = 0.0
    n = len(values)
    for v in values:
        total += v
    return total / n

def sample_std(values):
    """Unbiased sample standard deviation: sqrt(sum((xi-xbar)^2)/(n-1))"""
    n = len(values)
    if n < 2:
        raise ValueError("Need at least 2 values for sample std")
    xbar = mean(values)
    ss = 0.0
    for x in values:
        d = x - xbar
        ss += d * d
    var = ss / (n - 1)
    return sqrt_newton(var)

def t_critical_975(df):
    """
    t_{0.975, df} lookup for 95% two-sided intervals.
    Enough for small n. Extend if you want.
    """
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
    }
    if df in table:
        return table[df]
    # For df > 30, t is close to 1.96 (normal approx)
    return 1.96

def prediction_interval_95(values):
    """
    95% prediction interval for next observation:
    x_{n+1} in xbar ± t_{0.975, n-1} * s * sqrt(1 + 1/n)
    """
    n = len(values)
    xbar = mean(values)
    s = sample_std(values)
    df = n - 1
    t = t_critical_975(df)

    factor = sqrt_newton(1.0 + 1.0 / n)
    margin = t * s * factor

    lower = xbar - margin
    upper = xbar + margin
    return xbar, s, t, margin, lower, upper

def main():
    # Your sample
    values = [44, 51, 32, 44, 40]

    xbar, s, t, margin, lower, upper = prediction_interval_95(values)

    print("Data:", values)
    print("n =", len(values))
    print("Mean (prediction point) =", round(xbar, 4))
    print("Sample std s =", round(s, 4))
    print("t_0.975,df =", round(t, 4), " (df =", len(values) - 1, ")")
    print("Margin =", round(margin, 4))
    print("95% prediction interval for next value:")
    print("[", round(lower, 4), ",", round(upper, 4), "]")

if __name__ == "__main__":
    main()
