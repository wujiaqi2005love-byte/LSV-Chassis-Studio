"""Paired-response models. Inputs are normalized designs and optional cheap L1 outputs."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

METHODS = ("L1", "RSM", "GP", "RF", "XGB", "MLP5", "PhysicsGP",
           "ResidualGP", "ResidualXGB", "AR1GP")
CHEAP_INPUT = {"L1", "PhysicsGP", "ResidualGP", "ResidualXGB", "AR1GP"}


class Emulator:
    """Shared ARD kernel for standardized outputs. AR1 conditions on observed L1."""
    def __init__(self, method, seed):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.seed = seed

    def features(self, x, low):
        return np.column_stack([x, low]) if self.method == "PhysicsGP" else x

    def fit(self, x, low, high):
        name = self.method
        self.rho = np.zeros(high.shape[1])
        if name == "L1":
            return self
        if name.startswith("Residual"):
            self.rho[:] = 1
        if name == "AR1GP":
            a = low - low.mean(0)
            b = high - high.mean(0)
            denom = (a*a).sum(0)
            self.rho = np.divide((a*b).sum(0), denom, out=np.ones_like(denom), where=denom>1e-12)
        self.scaler = StandardScaler()
        z = self.scaler.fit_transform(self.features(x, low))
        delta = high - low*self.rho
        self.center = delta.mean(0)
        self.scale = np.where(np.ptp(delta,axis=0)>1e-12, delta.std(0), 0.)
        y = (delta-self.center)/np.where(self.scale>0,self.scale,1)
        if name.endswith("GP"):
            model = GaussianProcessRegressor(kernel=Matern(np.full(z.shape[1],3.), (.1, 100.), nu=2.5),
                                             alpha=1e-5, random_state=self.seed)
        elif name == "RF":
            model = RandomForestRegressor(n_estimators=100, random_state=self.seed, n_jobs=1)
        elif name.endswith("XGB"):
            from xgboost import XGBRegressor
            model = XGBRegressor(n_estimators=70, learning_rate=.08, max_depth=3,
                                 random_state=self.seed, n_jobs=1)
        elif name == "RSM":
            model = make_pipeline(PolynomialFeatures(2, include_bias=False), Ridge(alpha=1.))
        else:
            self.members = [MLPRegressor(hidden_layer_sizes=(48,32), activation="tanh",
                                         solver="lbfgs", max_iter=350, random_state=self.seed+i).fit(z,y)
                            for i in range(5)]
            return self
        self.model = model.fit(z, y)
        return self

    def predict(self, x, low):
        if self.method == "L1":
            return low.copy(), np.zeros_like(low)
        z = self.scaler.transform(self.features(x,low))
        if self.method.endswith("GP"):
            mean, spread = self.model.predict(z, return_std=True)
        elif self.method == "MLP5":
            preds = np.array([m.predict(z) for m in self.members])
            mean, spread = preds.mean(0), preds.std(0)
        else:
            mean = self.model.predict(z)
            spread = np.zeros_like(mean)
        return low*self.rho + self.center + mean*self.scale, spread*self.scale


def calibrate(method, seed, x, low, high):
    """Cross-fitted RMS error, with a numerical floor for deterministic outputs."""
    err = np.empty_like(high)
    for train, val in KFold(4, shuffle=True, random_state=seed).split(x):
        model = Emulator(method,seed).fit(x[train],low[train],high[train])
        err[val] = high[val] - model.predict(x[val],low[val])[0]
    return np.maximum(np.sqrt(np.mean(err**2,axis=0)), 1e-8*np.maximum(1,abs(high).mean(0)))


def metrics(y, mean, sigma):
    err = mean-y
    mse = (err**2).mean(0)
    var = y.var(0)
    return dict(rmse=np.sqrt(mse), mae=np.abs(err).mean(0), max_error=np.abs(err).max(0),
                r2=1-np.divide(mse,var,out=np.full_like(mse,np.nan),where=np.ptp(y,axis=0)>1e-10),
                nll=(.5*(err/sigma)**2+np.log(sigma)+.5*np.log(2*np.pi)).mean(0),
                coverage=(np.abs(err)<=1.644853627*sigma).mean(0), width=2*1.644853627*sigma)


def classification(y, pred):
    true = (y[:,6:]<=1e-9).all(1)
    guess = (pred[:,6:]<=1e-9).all(1)
    return dict(test=len(y), feasible=int(true.sum()), predicted=int(guess.sum()),
                false_pass=int((guess & ~true).sum()), false_reject=int((~guess & true).sum()))
