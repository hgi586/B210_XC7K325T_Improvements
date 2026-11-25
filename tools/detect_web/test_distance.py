#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tracker of distance.py: python3 test_distance.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import distance as D
d=lambda c,o=10,s=True: dict(solid=s,over=o,cfo_hz=c); z=lambda n: dict(count=n)
t=D.Tracker(); L=lambda *a: t.classify(*a)[0]
assert L([d(1000)],z(0))=='indetermine' and L([],z(3))=='rien' and L([d(1000,1.1,False)],z(0))=='rien'
assert L([d(-5845)],z(1670))=='drone' and L([d(-5849)],z(1600))=='drone'
assert L([d(-5700,1.4)],z(0))=='probable' and L([d(2000,5)],z(0))=='autre' and L([],z(40))=='zc' and L([d(9300,3)],z(0))=='probable'  # ground form +9.3 kHz = same mod 15 kHz
assert L([d(2000,8),d(-5800,2)],z(0))=='probable'
t=D.Tracker(); [t.classify([d(2000)],z(500)) for _ in range(2)]; [t.classify([d(-5845)],z(1600)) for _ in range(3)]; assert abs(t.ref()+5845)<1
t=D.Tracker(); [t.classify([d(x)],z(900)) for x in (7490,-7495,7495,-7490)]; assert abs(D.circ(t.ref()-7500,15e3))<10      # wrap-around
assert L([d(-7480)],z(0))=='probable'
P = D.parse
assert P("120") == (120, None) and P("d120") == (120, None) and P("h30") == (None, 30) and P(" h 30 ") == (None, 30)
assert P("120 30") == P("120h30") == P("120 h30") == P("d120 h30") == P("d 120 h 30") == (120, 30)
assert P("") is None and P("d") is None and P("h") is None and P("120 h") is None and P("h30 120") is None and P("12 3 4") is None
assert P("120.5 h30,2") == (120.5, 30.2) and P("1.2.3") is None and D.place(120.5, 30.0) == "D 120.5 H 30"
assert D.slant(30, 40) == 50 and D.slant(120, None) is None and D.slant(0, 0) == 0
assert D.place(None, None) == "?" and D.place(120, None) == "D 120 H ?"
print("ok")
