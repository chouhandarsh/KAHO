"""Cross-check implementation with independently computed rational SI references."""
from fractions import Fraction
from math import isclose

from preservation import transmission_s,upload_j,retirement_j,retirement_pct
from versioned import PAYLOADS

DISTANCES=(0,100,300,500,750,1000,1400)
RATES=(.1,.5,1,5,10,20)


def analytical_rows():
    table=[]
    for model,size in (("none",0),("light",137825),("full",44872481)):
        assert model=="none" or PAYLOADS[model]["bytes"]==size
        for rate in RATES:
            bps=int(rate*1_000_000)
            reference_t=Fraction(8*size,bps)
            ref_upload=160*reference_t
            t=transmission_s(size,bps)
            j=upload_j(0,t,160)
            assert isclose(t,float(reference_t),rel_tol=1e-13) and isclose(j,float(ref_upload),rel_tol=1e-13)
            for d in DISTANCES:
                # 180 J/s and 10 m/s produce exactly 18 J/m.
                reference=54000+18*d+ref_upload
                actual=retirement_j(d/10*180,j,54000)
                pct=retirement_pct(actual,270000)
                assert isclose(actual,float(reference),rel_tol=1e-13)
                assert isclose(pct,float(reference/2700),rel_tol=1e-13)
                table.append(dict(model=model,bytes=size,rate_mbps=rate,distance_m=d,
                                  wire_s=t,eq19_upload_j=j,return_j=18*d,threshold_j=actual,threshold_pct=pct))
    return table
