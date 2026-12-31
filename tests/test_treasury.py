import unittest
import numpy as np
from treasury import portfolio, metrics, liquidity, reconcile, present_value, CASH, bootstrapped_curve, rate_tree, tree_price, holding_period_return, CURVE, TENORS

class TreasuryTests(unittest.TestCase):
    def test_zero_coupon(self):
        self.assertAlmostEqual(present_value(100,12,0,5),100/1.05)
    def test_rate_shock_and_credit_shock(self):
        p=portfolio(100,50)
        self.assertTrue((p.StressPnL<0).all())
        self.assertAlmostEqual(metrics(portfolio())["stress_pnl"],0)
        self.assertGreater(metrics(portfolio(-100,0))["stress_pnl"],0)
    def test_credit_only(self):
        p=portfolio(0,100)
        self.assertTrue(np.allclose(p.loc[p.Issuer=="US Treasury","StressPnL"],0))
        self.assertTrue((p.loc[p.Issuer!="US Treasury","StressPnL"]<0).all())
    def test_liquidity_reconciles(self):
        p=portfolio(); l=liquidity(p)
        self.assertAlmostEqual(l.ClosingCash.iloc[-1],CASH+(l.Principal+l.Coupon-l.ForecastOutflow).sum())
        self.assertAlmostEqual(l.Principal.sum(),p.loc[p.Months<=6,"Par"].sum())
    def test_known_custodian_breaks_and_tolerance(self):
        r=reconcile(portfolio())
        self.assertEqual(dict(zip(r.ID,r.Status))["C03"],"Value break")
        self.assertEqual(dict(zip(r.ID,r.Status))["C04"],"Missing position")
        self.assertEqual((reconcile(portfolio(),20000).Status!="Matched").sum(),1)
    def test_nav_and_dv01(self):
        p=portfolio(); m=metrics(p)
        self.assertAlmostEqual(m["nav"],CASH+p.MV.sum())
        self.assertAlmostEqual(m["dv01"],p.DV01.sum())
        self.assertGreater(m["duration"],0)
    def test_curve_bootstrap_and_lattice(self):
        yields=np.interp([12,24,36],TENORS,CURVE)
        d,z,f=bootstrapped_curve(yields)
        for i,y in enumerate(yields/100):
            self.assertAlmostEqual(100*(y*sum(d[:i+1])+d[i]),100)
        for vol in (0,.15,.4):
            price,_=tree_price(rate_tree(yields,vol),yields[-1])
            self.assertAlmostEqual(price,100,places=8)
        self.assertAlmostEqual((1+z[1])**2,(1+z[0])*(1+f[1]))
    def test_holding_period_return(self):
        self.assertAlmostEqual(holding_period_return(3,3,3),.03)
    def test_convexity(self):
        p=portfolio()
        self.assertTrue((p.Convexity>0).all())
        change=portfolio(200,0).StressPnL.sum()
        linear=-p.DV01.sum()*200
        second=linear+.5*(p.MV*p.Convexity).sum()*.02**2
        self.assertLess(abs(second-change),abs(linear-change))
    def test_live_controls(self):
        from streamlit.testing.v1 import AppTest
        from pathlib import Path
        at=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=30).run()
        self.assertFalse(at.exception)
        metric=lambda name: next(x.value for x in at.metric if x.label==name)
        initial=metric("Stress P&L")
        at.slider(key="tr_rate").set_value(200).run()
        self.assertFalse(at.exception)
        self.assertNotEqual(initial,metric("Stress P&L"))
        at.number_input(key="tr_tol").set_value(20000.).run()
        self.assertEqual(metric("Open reconciliation breaks"),"1")

if __name__=="__main__":unittest.main()

