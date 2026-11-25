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
print("ok")
