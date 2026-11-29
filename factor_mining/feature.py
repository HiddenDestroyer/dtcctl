# free signals: https://194-242-56-10.sslip.io/m/gh
from calculate import ts_Corr, ts_Delay
import pandas as pd

def get_features(Open, High,Low, Close,Volume,Amount, VWAP ):
    forms = [
                    'ts_Corr(Close,Volume,120)',
                    'ts_Corr(Close/ts_Delay(Close,1)-1,Volume,120)',
                    'ts_Corr(ts_Delay(Close,1),Volume,120)',
                    'ts_Corr(Close,ts_Delay(Volume,1),120)',
                    'ts_Corr(ts_Delay(Close/ts_Delay(Close,1)-1,1),Close/ts_Delay(Close,1)-1,120)',
                    # 'ts_Corr(ts_Delay(Close/ts_Delay(Close,1)-1,1),Close,120)',
                    # 'ts_Corr(Volume,Volume-ts_Delay(Volume,1),120)',
                    # 'ts_Corr(Volume-ts_Delay(Volume,1), Volume-ts_Delay(Volume,1) - ts_Delay(Volume-ts_Delay(Volume,1),1),120)',
                    # 'ts_Corr(VWAP,Volume,120)',
                    # 'ts_Corr(VWAP/ts_Delay(VWAP,1)-1,Volume,120)',
                    # 'ts_Corr(ts_Delay(VWAP,1),Volume,120)',
                    # 'ts_Corr(VWAP,ts_Delay(Volume,1),120)',
                    # 'ts_Corr(ts_Delay(VWAP/ts_Delay(VWAP,1)-1,1),VWAP/ts_Delay(VWAP,1)-1,120)',
                    # 'ts_Corr(ts_Delay(VWAP/ts_Delay(VWAP,1)-1,1),VWAP,120)',
                    # 'ts_Corr(Volume,Volume-ts_Delay(Volume,1),120)',
                    # 'ts_Corr(Volume-ts_Delay(Volume,1), Volume-ts_Delay(Volume,1) - ts_Delay(Volume-ts_Delay(Volume,1),1),120)',
                    ]
    features = {}
    for v in range(len(forms)):
        features['feature' + str(v)] = eval(forms[v])
    return features


def get_pn_features(Open, High,Low, Close,Volume,Amount, VWAP ):
    forms = [
                    '-1*ts_Corr(Close,Volume,120)',
                    'ts_Corr(Close/ts_Delay(Close,1)-1,Volume,120)',
                    '-1*ts_Corr(ts_Delay(Close,1),Volume,120)',
                    '-1*ts_Corr(Close,ts_Delay(Volume,1),120)',
                    '-1*ts_Corr(ts_Delay(Close/ts_Delay(Close,1)-1,1),Close/ts_Delay(Close,1)-1,120)',
                    # 'ts_Corr(ts_Delay(Close/ts_Delay(Close,1)-1,1),Close,120)',
                    # 'ts_Corr(Volume,Volume-ts_Delay(Volume,1),120)',
                    # 'ts_Corr(Volume-ts_Delay(Volume,1), Volume-ts_Delay(Volume,1) - ts_Delay(Volume-ts_Delay(Volume,1),1),120)',
                    # 'ts_Corr(VWAP,Volume,120)',
                    # 'ts_Corr(VWAP/ts_Delay(VWAP,1)-1,Volume,120)',
                    # 'ts_Corr(ts_Delay(VWAP,1),Volume,120)',
                    # 'ts_Corr(VWAP,ts_Delay(Volume,1),120)',
                    # 'ts_Corr(ts_Delay(VWAP/ts_Delay(VWAP,1)-1,1),VWAP/ts_Delay(VWAP,1)-1,120)',
                    # 'ts_Corr(ts_Delay(VWAP/ts_Delay(VWAP,1)-1,1),VWAP,120)',
                    # 'ts_Corr(Volume,Volume-ts_Delay(Volume,1),120)',
                    # 'ts_Corr(Volume-ts_Delay(Volume,1), Volume-ts_Delay(Volume,1) - ts_Delay(Volume-ts_Delay(Volume,1),1),120)',
                    ]
    features = {}
    for v in range(len(forms)):
        features['feature' + str(v)] = eval(forms[v])
    return features







