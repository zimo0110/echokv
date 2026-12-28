import sys, json, numpy as np
for f in sys.argv[1:]:
    rows = json.load(open(f)); print(f.split("/")[-1], "| damage / INT4's: ratio of means, worst ratio, share worse")
    G = [("text", lambda r: r["w"] not in ("needle", "lookup")), ("tasks", lambda r: r["w"] in ("needle", "lookup"))]
    for b in ("@3.5", "@3"):
        print("  " + b + " " * 32 + "".join(f"{g} ({sum(map(p, rows))})".ljust(28) for g, p in G) + "all, geo mean of request ratios")
        for k in [k for k in rows[0] if k.endswith(b)]:
            o = ""
            for g, p in G:
                x = np.array([[r[k], r["INT4"]] for r in rows if p(r)]); q = x[:, 0] / x[:, 1]; o += f"{x[:,0].mean()/x[:,1].mean():6.2f} {q.max():7.2f} {(q>1).mean():5.0%}".ljust(28)
            q = np.array([r[k] / r["INT4"] for r in rows]); print(f"  {k:36s}" + o + f"{np.exp(np.log(q).mean()):.2f}")
