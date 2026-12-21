import sys, time, json
sys.path.insert(0, '..')
from framework.Database.Aircrafts.baseline_aircraft_parameters import initialize_aircraft_parameters
from framework.Optimization.aircraft_family_multiobjective import objective_function  # no Caso 3 DD: aircraft_family_DD_multiobjective
pts = json.loads(sys.argv[1])
for p in pts:
    t=time.time(); r = objective_function(initialize_aircraft_parameters(), p)
    print('RESULT', p, r, round(time.time()-t,1), 's', flush=True)
