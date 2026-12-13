"""Apply the Phase 5 selection gate only on the pre-registered full design."""
from phase5_data import OUT, CFG, TARGETS
import pandas as pd
from scipy.stats import wilcoxon


def select(scores, cost):
    results = []
    for (pid, target), group in scores[scores.n==100].groupby(["platform","target"]):
        summary = group.groupby("method").agg(coverage=("coverage","mean"),rmse=("rmse","median"))
        eligible = summary[summary.coverage.between(.85,.95)].sort_values("rmse")
        winner = None
        if not eligible.empty:
            pivot = group.pivot(index="seed",columns="method",values="rmse")
            best = eligible.index[0]
            tied = [best]
            for m in eligible.index[1:]:
                diff = pivot[m]-pivot[best]
                if (diff==0).all() or wilcoxon(diff).pvalue>.05:
                    tied.append(m)
            time = cost[(cost.platform==pid)&(cost.n==100)].groupby("method").with_l1_s.median()
            winner = min(tied,key=lambda m:(time[m],m))
        results.append(dict(platform=pid,target=target,winner=winner,eligible=len(eligible),
                            reference="SIM-L2"))
    return pd.DataFrame(results)


if __name__=="__main__":
    root = OUT/"full"
    metrics = pd.read_csv(root/"metrics.csv")
    cost = pd.read_csv(root/"decisions.csv")
    counts = metrics[metrics.n==100].groupby(["platform","target","method"]).seed.nunique()
    if (len(counts)!=len(CFG["platforms"])*len(TARGETS)*10 or not counts.eq(10).all()
            or not cost.test.eq(2000).all()):
        raise ValueError("Full benchmark incomplete")
    select(metrics,cost).to_csv(root/"selection.csv",index=False)
