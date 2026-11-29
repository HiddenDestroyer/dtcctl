# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import pandas as pd
import numpy as np
from scipy.stats import norm

def ts_Delay(s1, n):
    n = int(n)
    tem = s1.copy()
    tem1 = tem.shift(n, axis=0)
    return tem1


def ts_Mean(s1, n):
    n = int(n)
    if n == 0:
        return s1
    tem = s1.copy()
    tem1 = tem.rolling(n, axis=0, min_periods=1).mean()
    return tem1


def ts_Stdev(s1, n):
    n = int(n)
    if n <= 1:
        n = 2
    tem = s1.copy()
    tem1 = tem.rolling(n, axis=0, min_periods=1).std()
    return tem1

def ts_Delta(s1, n):
    n = int(n)
    tem = s1.copy()
    tem1 = tem-tem.shift(n, axis=0)
    return tem1

def ts_Min(s1, n):
    n = int(n)
    if n == 0:
        return s1
    tem = s1.copy()
    tem1 = tem.rolling(n, axis=0, min_periods=1).min()
    return tem1

def ts_Max(s1, n):
    n = int(n)
    if n == 0:
        return s1
    tem = s1.copy()
    tem1 = tem.rolling(n, axis=0, min_periods=1).max()
    return tem1


def ts_Skewness(s1, n):
    n = int(n)
    if n <= 2:
        n = 3
    tem = s1.copy()
    tem1 = tem.rolling(n, axis=0, min_periods=1).skew()
    return tem1

def ts_Kurtosis(s1, n):
    n = int(n)
    if n <= 3:
        n = 4
    tem = s1.copy()
    tem1 = tem.rolling(n, axis=0, min_periods=1).kurt()
    return tem1


def ts_Corr(s1, s2, n):
    n = int(n)
    if n <= 1:
        n = 5
    tem1 = s1.copy()
    tem2 = s2.copy()
    tem1[tem2.isna()] = np.nan
    tem2[tem1.isna()] = np.nan
    tem1_m = tem1.rolling(n, min_periods=1).mean()
    tem2_m = tem2.rolling(n, min_periods=1).mean()
    tem_prod_m = (tem1 * tem2).rolling(n, min_periods=1).mean()
    tem1_std = tem1.rolling(n, min_periods=1).std(ddof=0)
    tem2_std = tem2.rolling(n, min_periods=1).std(ddof=0)
    res = (tem_prod_m - tem1_m * tem2_m) / (tem1_std * tem2_std)
    return res.replace([-np.inf, np.inf], np.nan)

def ts_Cov(s1, s2, n):
    n = int(n)
    if n <= 1:
        n = 2
    tem1 = s1.copy()
    tem2 = s2.copy()
    tem1[tem2.isna()] = np.nan
    tem2[tem1.isna()] = np.nan
    tem1_m = tem1.rolling(n, axis=0, min_periods=1).mean()
    tem2_m = tem2.rolling(n, axis=0, min_periods=1).mean()
    tem_prod_m = (tem1 * tem2).rolling(n, axis=0, min_periods=1).mean()
    res = tem_prod_m - tem1_m * tem2_m
    return res

def ts_Regression(s1, s2, n, rettype):
    n = int(n)
    if n <= 2:
        n = 3
    tem1 = s1.copy()
    tem2 = s2.copy()
    tem1[tem2.isna()] = np.nan
    tem2[tem1.isna()] = np.nan
    tem1_m = tem1.rolling(n, axis=0, min_periods=1).mean()
    tem2_m = tem2.rolling(n, axis=0, min_periods=1).mean()
    tem_prod_m = (tem1 * tem2).rolling(n, axis=0, min_periods=1).mean()
    tem2_var = tem2.rolling(n, axis=0, min_periods=1).var(ddof=0)
    beta = (tem_prod_m - tem1_m * tem2_m) / tem2_var
    beta = beta.replace([np.inf, -np.inf], np.nan)
    # if rettype == 'A':
    #     return beta
    const = tem1_m - beta * tem2_m
    # if rettype == 'B':
    #     return const
    y_est = const + beta * tem2
    # if rettype == 'C':
        # return y_est
    resid = tem1 - y_est
    # if rettype == 'D':
    return resid

# rank1.sub(cut, axis=0)
def ts_TransNorm(s1,n):  # ts normalization
    n =  int(n)
    if n <30:
        n = 30
    dfCleaned = s1.copy()
    df = (dfCleaned.rolling(window=n, min_periods=1).rank(ascending=True, pct=True)) - 1 / n / 2
    z = np.array(df)
    zz = norm.ppf(z)
    zzz = pd.DataFrame(zz, index =df.index, columns = df.columns)
    return zzz


def ts_Decay(dataTD, nPrds):
    nPrds = int(nPrds)
    if nPrds > 0:
        w = np.array([1-1/nPrds*(i-1) for i in range(nPrds,0,-1)])
        w = w / sum(w)
        transformedTD = dataTD*w[-1]
        for i in range(nPrds-1):
            transformedTD = transformedTD+np.roll(dataTD,shift=nPrds-i-1,axis=0)*w[i]
        transformedTD[:nPrds] = np.nan
        return transformedTD
    else:
        return dataTD


def ts_Sum(s1: any, NPrds: int) -> any:
    '''
    取data在過去NPrds時間窗口內的總和。
    input:
        data: pd.DataFrame、np.array, numeric 2-d, M * N
        NPrds: int, numeric 1-d
    output:
        newData: pd.DataFrame、np.array(depend on dtype of data), numeric 2-d, M * N
    '''
    NPrds = int(NPrds)
    if NPrds < 3:
        NPrds = 3
    data = s1.copy()
    newData = data.rolling(window=NPrds, min_periods=1).sum()
    return newData



def pn_TransNorm(s1):  # normalization
    # print(s1)
    dfCleaned = s1.copy()
    rank_ = dfCleaned.rank(pct=True, axis=1)
    cut = rank_.min(axis=1) / 2
    rank_ = rank_.sub(cut, axis=0)
    out = pd.DataFrame(norm.ppf(np.array(rank_)), index=rank_.index, columns=rank_.columns)
    return out



def Repmat(f_,lowBan):
    a = np.array([lowBan.values]).T
    c = np.tile(a,len(f_.columns))
    try:
        z = pd.DataFrame(c, index = f_.index, columns = f_.columns)
    except:
        c = np.reshape(c,(np.shape(c)[1],np.shape(c)[2]))
        z = pd.DataFrame(c, index = f_.index, columns = f_.columns)
    return z


def pn_CrossFit(s1,s2):
    x = s1.copy()
    y = s2.copy()
    b =( x.sub(x.mean(1),axis = 0) * y.sub(y.mean(1),axis = 0)).sum(1) / (x.sub(x.mean(1),axis = 0) * x.sub(x.mean(1),axis = 0)).sum(1)
    a = y.mean(1) - b * x.mean(1)
    res = y - (Repmat(x, a) + Repmat(x, b) * x)
    return res


def get_ls_post(f_D2):
    z_up = f_D2.copy()
    z_dn = f_D2.copy()
    z_up[z_up < 0] = 0
    z_dn[z_dn > 0] = 0
    z_up = z_up.div(z_up.sum(1), axis=0)
    z_dn = z_dn.div(z_dn.sum(1), axis=0) * -1
    return z_up.fillna(0) + z_dn.fillna(0)
