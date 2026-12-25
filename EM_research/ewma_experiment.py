"""Start news EM at a Kalman model equivalent to EWMA, then evaluate its forecasts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from em import fit_em, target_covariance
from kalman import filter_states
from model import Parameters
from market_data import (EARLIER_FOLDS, prepare, news_average_baseline,
                         weighted_average, regress, predict_readout)
from evaluation import metric, paired_bootstrap, block_weights
from utils import ROOT, DATA, csv_read, csv_write, dump, read, save_npz, sha


def fit_fold(spec):
    fold, max_iter, output = spec
    directory = output/"fits"/fold[0]
    directory.mkdir(parents=True,exist_ok=True)
    done = directory/"fit.json"
    if done.exists():
        return read(done)
    split = prepare("news",fold)
    y, prices, n, v, end = split.observations, split.targets["price"], split.n, split.v, split.end
    baseline, baseline_settings, _ = news_average_baseline(split,"price",exponential=True)
    alpha = baseline_settings["alpha"]
    if not 0 < alpha < 1:
        raise ValueError("The exact steady-state initialization requires 0 < alpha < 1")
    d = y.shape[1]
    D = target_covariance(y[:n])
    P0 = alpha*D
    initial = Parameters(np.eye(d),np.eye(d),alpha**2/(1-alpha)*D,D)
    checkpoints = {0,1,3,5,10,15,max_iter}
    starting_features = weighted_average(y[:v],alpha)
    candidates = []

    def score_checkpoint(step,p,filtered,row):
        if step not in checkpoints and not row.get("converged"):
            return
        val = filter_states(p,y[n:v],filtered["means"][-1],filtered["covs"][-1])
        train_states, val_states = filtered["means"][:-1], val["means"][:-1]
        end_mean,end_cov = val["means"][-1],val["covs"][-1]
        if step==0:
            np.testing.assert_allclose(filtered["means"],starting_features[:n],rtol=1e-10,atol=1e-11)
            np.testing.assert_allclose(val_states,starting_features[n-1:v-1],rtol=1e-10,atol=1e-11)
            train_states,val_states = starting_features[:n-1],starting_features[n-1:v-1]
            end_mean,end_cov = starting_features[-1],P0
        val_mse,penalty,arrays = regress(train_states,prices[1:n],val_states,prices[n:v])
        train_pred = predict_readout(train_states,arrays)
        row.update(val_price_mse=val_mse,ridge=penalty,
                   train_price_mse=float(np.mean((train_pred-prices[1:n])**2)),
                   train_embedding_mse=float(np.mean((filtered["observation_means"]-y[1:n])**2)*split.news_scale**2),
                   val_embedding_mse=float(np.mean((val["observation_means"]-y[n:v])**2)*split.news_scale**2))
        file = directory/f"step_{step}.npz"
        save_npz(file,**p.arrays(),**arrays,end_mean=end_mean,end_cov=end_cov)
        row["weights_sha256"] = sha(file)
        candidates.append(row.copy())
        print(fold[0],step,"validation MSE",val_mse,flush=True)

    fit = fit_em(y[1:n],d,max_iter=max_iter,shrink=.2,initial=initial,
                 covariance_target=D,initial_mean=y[0],initial_cov=P0,
                 regularize_initial=False,callback=score_checkpoint)
    positive = [r for r in candidates if r["step"]>0]
    if not positive:
        raise RuntimeError(f"{fold[0]}: {fit.error}")
    best_em = min(positive,key=lambda r:(r["val_price_mse"],r["step"]))
    best_all = min(candidates,key=lambda r:(r["val_price_mse"],r["step"]))
    result = dict(fold=fold[0],alpha=alpha,n_train=n,n_val=v-n,n_test=end-v,
                  status=fit.status,error=fit.error,candidates=candidates,
                  best_em_step=best_em["step"],best_step=best_all["step"])
    dump(directory/"selection.json",result)
    csv_write(directory/"history.csv",fit.history)
    rows=[]
    for r in candidates:
        step=r["step"]
        path=directory/f"step_{step}.npz"
        assert sha(path)==r["weights_sha256"]
        with np.load(path) as archive:
            arrays=dict(archive)
        p=Parameters(*(arrays[k] for k in ("A","B","Q","R")))
        filtered=filter_states(p,y[v:end],arrays["end_mean"],arrays["end_cov"])
        forecast=predict_readout(filtered["means"][:-1],arrays)
        if step==0:
            np.testing.assert_allclose(forecast,baseline,rtol=1e-8,atol=1e-5)
        embedding=np.mean((filtered["observation_means"]-y[v:end])**2,axis=1)*split.news_scale**2
        for i,value in enumerate(forecast,v):
            rows.append(dict(fold=fold[0],step=step,date=str(split.dates[i]),actual=prices[i],
                             prediction=value,embedding_mse=embedding[i-v]))
        del filtered
    csv_write(directory/"predictions.csv",rows)
    dump(done,result)
    return result


def summarize(output):
    fits=sorted((read(p) for p in output.glob("fits/*/fit.json")),key=lambda r:r["fold"])
    predictions=[]
    data={}
    for fit in fits:
        rows=csv_read(output/"fits"/fit["fold"]/"predictions.csv")
        predictions.extend(rows)
        for candidate in fit["candidates"]:
            step=candidate["step"]
            subset=[r for r in rows if int(r["step"])==step]
            data[fit["fold"],str(step)]=(
                np.array([float(r["actual"]) for r in subset]),
                np.array([float(r["prediction"]) for r in subset]),
                np.array([float(r["embedding_mse"]) for r in subset]), candidate)
        data[fit["fold"],"best_em"]=data[fit["fold"],str(fit["best_em_step"])]
        data[fit["fold"],"best_all"]=data[fit["fold"],str(fit["best_step"])]
    keys=set.intersection(*[{k for label,k in data if label==fit["fold"]} for fit in fits])
    keys=sorted(keys,key=lambda k:(not k.isdigit(),int(k) if k.isdigit() else k))
    metrics,pairs=[],[]
    for period,group in [(f["fold"],[f]) for f in fits]+[("all",fits)]:
        weights=np.concatenate([block_weights(f["n_test"],20,2000,20261220+i)
                                for i,f in enumerate(group)],axis=1)
        arrays={}
        for key in keys:
            parts=[data[f["fold"],key] for f in group]
            actual,forecast,embedding=(np.concatenate([p[i] for p in parts]) for i in range(3))
            records=[p[3] for p in parts]
            a=metric(actual,forecast,"price")
            train_n=sum(f["n_train"]-1 for f in group)
            val_n=sum(f["n_val"] for f in group)
            row=dict(period=period,step=key,n=len(actual),**a,embedding_mse=float(embedding.mean()))
            for name in ("price","embedding"):
                row[f"train_{name}_mse"]=sum((f["n_train"]-1)*r[f"train_{name}_mse"] for f,r in zip(group,records))/train_n
                row[f"val_{name}_mse"]=sum(f["n_val"]*r[f"val_{name}_mse"] for f,r in zip(group,records))/val_n
            row["objective_per_coordinate"]=sum(r["objective"] for r in records)/(384*train_n)
            metrics.append(row)
            arrays[key]=(actual,forecast)
        for key in keys[1:]:
            actual,forecast=arrays[key]
            _,baseline=arrays["0"]
            loss=(forecast-actual)**2-(baseline-actual)**2
            low,high=np.quantile(weights@loss/len(loss),[.025,.975])
            pairs.append(dict(period=period,step=key,reference="0",metric="mse",
                              delta=float(loss.mean()),low=float(low),high=float(high)))
    csv_write(output/"predictions.csv",predictions)
    csv_write(output/"metrics.csv",metrics)
    csv_write(output/"paired_bootstrap.csv",pairs)
    dump(output/"fits_summary.json",fits)
    print("EWMA results:",output,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds",nargs="+",choices=[f[0] for f in EARLIER_FOLDS],
                        default=[f[0] for f in EARLIER_FOLDS])
    parser.add_argument("--max-iter",type=int,default=15)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--output",type=Path,default=ROOT/"runs"/"ewma")
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    config=dict(max_iter=args.max_iter,data={name:sha(DATA/name) for name in ("sessions.csv","embeddings.npy")})
    path=output/"config.json"
    if path.exists() and read(path)!=config:
        raise ValueError("Run configuration changed. Use another --output folder.")
    dump(path,config)
    specs=[(fold,args.max_iter,output) for fold in EARLIER_FOLDS if fold[0] in args.folds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(fit_fold,spec) for spec in specs]):
            fit=future.result()
            print(fit["fold"],fit["status"],fit["best_step"],flush=True)
    summarize(output)


if __name__=="__main__":
    main()
