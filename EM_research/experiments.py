"""Reproduce the market comparison on the original MVP split."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from em import fit_em
from kalman import filter_states
from model import Parameters
from market_data import (prepare, market_initial, market_covariance_target,
                         regress, predict_readout)
from evaluation import GOALS, save_evaluation
from utils import ROOT, DATA, csv_read, csv_write, dump, read, save_npz, sha

DIMS = (1, 16, 64, 128, 256, 384)
MODES = ("prices", "news", "joint_price", "returns", "joint_return")


def fit_market(spec):
    mode, d, max_iter, output = spec
    directory = output/"fits"/mode/f"d{d}"
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/"fit.json").exists():
        return read(directory/"fit.json")
    start = time.perf_counter()
    split = prepare(mode)
    y, n, v, end, offset = split.observations, split.n, split.v, split.end, split.offset
    assert (n, v-n, end-v) == (2014, 754, 1006)
    train = y[:n-offset]
    goals = ("price", "return") if mode=="news" else ("return",) if offset else ("price",)
    shrink = 0. if mode in ("prices", "returns") else .2
    p = market_initial(train, d, mode)
    D = market_covariance_target(train, mode)
    best = {}
    checkpoints = {1, 5, 15, max_iter}

    def select(step, parameters, filtered, row):
        if step==0 or (step not in checkpoints and not row.get("converged")):
            return
        val = filter_states(parameters, y[n-offset:v-offset],
                            filtered["means"][-1], filtered["covs"][-1])
        for goal in goals:
            actual = split.targets[goal]
            if mode == "news":
                mse, penalty, arrays = regress(filtered["means"][1:n], actual[1:n],
                                                val["means"][:-1], actual[n:v])
            else:
                prediction = split.location + split.scale*val["observation_means"][:, -1]
                mse = float(np.mean((prediction-actual[n:v])**2))
                penalty, arrays = None, {}
            row[f"val_mse_{goal}"] = mse
            if goal not in best or mse < best[goal]["val_mse"]:
                path = directory/f"{goal}.npz"
                save_npz(path, **parameters.arrays(), **arrays,
                         end_mean=val["means"][-1], end_cov=val["covs"][-1])
                best[goal] = dict(step=step, val_mse=mse, ridge=penalty, sha256=sha(path))
        print(mode, d, step, {goal: row[f"val_mse_{goal}"] for goal in goals},flush=True)

    fit = fit_em(train, d, max_iter=max_iter, shrink=shrink, initial=p,
                 covariance_target=D, callback=select)
    if not best:
        raise RuntimeError(f"{mode}, d={d}: {fit.error or fit.status}")
    csv_write(directory/"history.csv",fit.history)
    result = dict(mode=mode,d=d,status=fit.status,error=fit.error,
                  iterations=fit.history[-1]["step"],best=best,
                  elapsed=time.perf_counter()-start)
    dump(directory/"selection.json",result)
    predictions = []
    for goal, choice in best.items():
        path = directory/f"{goal}.npz"
        assert sha(path)==choice["sha256"]
        with np.load(path) as archive:
            arrays = dict(archive)
        p = Parameters(*(arrays[k] for k in ("A","B","Q","R")))
        filtered = filter_states(p,y[v-offset:end-offset],arrays["end_mean"],arrays["end_cov"])
        if mode=="news":
            forecast = predict_readout(filtered["means"][:-1],arrays)
        else:
            forecast = split.location + split.scale*filtered["observation_means"][:,-1]
        assert len(forecast)==end-v and np.isfinite(forecast).all()
        predictions.extend(dict(goal=goal,mode=mode,d=d,date=str(split.dates[i]),
                                actual=float(split.targets[goal][i]),prediction=float(value))
                           for i,value in enumerate(forecast,v))
        del filtered
    csv_write(directory/"predictions.csv",predictions)
    dump(directory/"fit.json",result)
    return result


def summarize_run(output, max_iter):
    fits = sorted((read(p) for p in output.glob("fits/*/d*/fit.json")),
                  key=lambda r:(r["mode"],r["d"]))
    predictions, choices = [], []
    for fit in fits:
        folder=output/"fits"/fit["mode"]/f"d{fit['d']}"
        predictions.extend(csv_read(folder/"predictions.csv"))
    for goal,modes in GOALS.items():
        for mode in modes:
            candidates = [r for r in fits if r["mode"]==mode and goal in r["best"]]
            if candidates:
                best = min(candidates,key=lambda r:(r["best"][goal]["val_mse"],r["d"]))
                choices.append(dict(goal=goal,mode=mode,d=best["d"],**best["best"][goal]))
    dump(output/"fits_summary.json",fits)
    save_evaluation(output,predictions,choices,max_iter)
    print(f"Results saved in {output}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dims",nargs="+",type=int,default=list(DIMS))
    parser.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    parser.add_argument("--max-iter",type=int,default=15)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--output",type=Path,default=ROOT/"runs"/"mvp")
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    config=dict(max_iter=args.max_iter,split=[2017,2020,2024],
                data={name:sha(DATA/name) for name in ("sessions.csv","embeddings.npy")})
    path=output/"config.json"
    if path.exists() and read(path)!=config:
        raise ValueError("Run configuration changed. Use another --output folder.")
    dump(path,config)
    specs=[(mode,d,args.max_iter,output) for d in args.dims for mode in args.modes]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(fit_market,spec) for spec in specs]):
            r=future.result()
            print("DONE",r["mode"],r["d"],r["status"],flush=True)
    summarize_run(output,args.max_iter)


if __name__=="__main__":
    main()
