import study as s, vehicle_proposed as VP
for c in "ABC":
    t,d=s.car(c); r=s.compare(t,d,{k:b for k,(b,f) in VP.PARAMS.items()},d)
    print(c,{v:{k:round(x,2) for k,x in r[v].items()} for v in r}, "power-limit kmh",round(t["power"]/t["f_drive_max"]*3.6))
