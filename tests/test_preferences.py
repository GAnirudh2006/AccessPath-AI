import unittest
from accesspath.preferences import preview

class PreferenceTests(unittest.TestCase):
    current = dict(profile="Walking aid",max_grade=3.5,smooth=False,step_free=False)

    def check(self,text,changes,unresolved=False):
        result=preview(text,self.current)
        self.assertEqual(bool(result.pop("unresolved")),unresolved)
        self.assertEqual(result, self.current | changes)

    def test_grade_only(self):
        self.check("Please maximum slope of 4.5 percent.",{"max_grade":4.5})

    def test_multiple(self):
        self.check("Avoid steps and prefer smooth pavement.",{"step_free":True,"smooth":True})

    def test_negation(self):
        self.check("Don't avoid stairs.",{},True)

    def test_conflict(self):
        self.check("Step-free route, stairs are fine.",{},True)

    def test_unknown(self):
        self.check("Keep me near benches.",{},True)

    def test_profile_preserves_custom_limits(self):
        self.check("I use an electric wheelchair.",{"profile":"Powered wheelchair"})

    def test_partial(self):
        self.check("Maximum grade 2%; sheltered paths",{"max_grade":2},True)

    def test_bounds(self):
        self.check("maximum grade -2%",{},True)

    def test_conditional(self):
        self.check("Avoid stairs if the lift is closed",{},True)
