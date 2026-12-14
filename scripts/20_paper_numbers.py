"""Write paper/numbers.tex and paper/table_scales.tex from the fit and validation outputs."""
import os, sys; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import config as cfg
import json, pandas as pd
import os
F=json.load(open("data/fit_L1_plx_uw_kG0.json"))
m={"Ncal":f"{F['N']:,}","wcore":f"{F['w'][0]:.2f}","kHglobal":f"{F['kH']:.2f}","kGglobal":f"{F['kG']:.2f}","rmsfield":f"{F['rms_field_mas']:.2f}","levmax":f"{100*F['leverage_max']:.2f}\\%"}
if os.path.exists("data/val_nss_orbits.csv"):
    V=pd.read_csv("data/val_nss_orbits.csv").iloc[0]
    m.update({"Nnss":f"{int(V['N']):,}","rfive":f"{V['median |r| 5p [mas]']:.1f}","rnss":f"{V['median |r| NSS [mas]']:.1f}","pfive":f"{V['pct>3sig 5p']:.0f}","pnss":f"{V['pct>3sig NSS']:.0f}"})
else: print("SKIP: 20_paper_numbers.py NSS numbers (Nnss, rfive, rnss, pfive, pnss) - needs data/val_nss_orbits.csv (17, 18: optional NSS validation)")
open("paper/numbers.tex","w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k,v in m.items()))
rows=[]
for g,lab in (("0-6","$<6$"),("6-7","6--7"),("7-8","7--8"),("8-9","8--9"),("9-10","9--10"),("10-14","$>10$")):
    j=json.load(open(f"data/fit_L1_plx_uw_kG0_G{g}_joint.json")); p=json.load(open(f"data/fit_L1_plx_uw_kG1_G{g}_joint_pm.json"))
    rows.append(f"{lab} & {j['N']:,} & {j['kH']:.2f} & {p['kH']:.2f} & {j['kG']:.2f} & ${j['plx_offset']:+.3f}$\\\\")
open("paper/table_scales.tex","w").write("\n".join(rows)+"\n\\bottomrule\n"); print(m)
