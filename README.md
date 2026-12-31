# Fixed-income portfolio & Treasury analytics

Quantitative financial research application by David Njihia Ndungu. Examines interest-rate and credit-spread exposure, term-structure valuation, risk-adjusted pricing, liquidity coverage, and position-level reporting controls.

**Market data (December 2–3, 2025):** [U.S. Treasury par yields](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?field_tdr_date_value=202512&type=daily_treasury_yield_curve), [Federal Reserve 60-day AA nonfinancial commercial paper](https://fred.stlouisfed.org/data/DCPN2M), [ICE BofA US Corporate Index OAS via FRED](https://fred.stlouisfed.org/data/BAMLC0A0CM). Observations are embedded with fixed dates; no live feeds. The corporate index spread and commercial-paper term adjustment are reference proxies, not security-specific quotations.

Research allocation, coupons, cash requirements, limits and reconciliation test records are explicitly defined model inputs, not actual corporate holdings or proprietary data. Methods include discounted cash flow, duration, convexity, DV01, spot/forward bootstrapping, a calibrated lognormal binomial short-rate lattice, holding-period return, sensitivity scenarios, liquidity roll-forward, and reconciliation controls. The annual coupon convention for the term structure approximates published par yields. The interface extends methods covered in computational finance research and does not represent work for an institutional client.

Run `pip install -r requirements.txt` then `streamlit run app.py`. Test: `python -m unittest discover -s tests`.
