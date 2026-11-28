import numpy as np
def hampel(x, ventana='31min', k=4.0, rango=(0.15,2.5)):
    x=x.astype(float).where(lambda s:(s>=rango[0])&(s<=rango[1]))
    med=x.rolling(ventana,center=True,min_periods=5).median()
    mad=(x-med).abs().rolling(ventana,center=True,min_periods=5).median()*1.4826
    out=(x-med).abs()>k*np.maximum(mad,0.01)
    return x.where(~out), out