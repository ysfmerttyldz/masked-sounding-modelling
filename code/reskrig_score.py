s=open("rk_swot_score.py").read(); s=s.replace("rks_","resk_"); a=s.index("V=["); b=s.index("]",a)+1; s=s[:a]+'V=["residual kriging, mean 0","residual kriging, mean unknown"]'+s[b:]
s=s.replace("b0+v[i]","E0+v[i]").replace("; E={",'; E0=M[k]-y; E={',1).replace('b0=Q["M"][k]-T[1][k]-y[k];','b0=Q["M"][k]-T[1][k]-y[k]; E0=Q["M"][k]-y[k];')
s=s.replace('''print(f"     ours against {m}:''','''g=100*(1-np.sqrt(S[m][I].sum(1)/S["mean"][I].sum(1))); print(f"     {m} over mean {100*(1-np.sqrt(S[m].sum()/S['mean'].sum())):.1f}% [{np.quantile(g,.025):.1f}, {np.quantile(g,.975):.1f}]"); print(f"     ours against {m}:''')
exec(s)
