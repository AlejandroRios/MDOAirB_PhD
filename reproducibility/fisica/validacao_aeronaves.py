import sys, pickle, json
import os; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from framework.Database.Aircrafts.baseline_aircraft_parameters import initialize_aircraft_parameters
from framework.Sizing.airplane_sizing_check import airplane_sizing
cases={'E175':[72.7,93,30,23.5,-3,38,78,4,2000,10],
       'E195':[92.5,89,30,23.5,-3,38,108,4,2300,10],
       'A320':[122.6,95,24,25,-3,37,150,6,3000,10]}
n=sys.argv[1]
st,fl,v=airplane_sizing(initialize_aircraft_parameters(), cases[n])
pickle.dump(v,open(f'phys_val_{n}.pkl','wb'))
a=v['aircraft']; e=v['engine']
out=dict(case=n,status=st,flags=fl,MTOW=a['maximum_takeoff_weight'],OEW=a['operational_empty_weight'],MLW=a['maximum_landing_weight'],
 wing=v['wing']['weight'],fus=v['fuselage']['weight'],ht=v['horizontal_tail']['weight'],vt=v['vertical_tail']['weight'],nac=v['nacelle']['weight'],
 mlg=v['main_landing_gear']['weight'],nlg=v['nose_landing_gear']['weight'],eng=e['weight'],thrust=float(e['maximum_thrust']),
 struct=a['structural_weight'],pp=a['power_plant_weight'],fixed=a['fixed_equipment_weight'],fus_len=v['fuselage']['length'],fus_w=v['fuselage']['width'],
 alt=v['operations']['cruise_altitude'],htS=v['horizontal_tail']['area'],vtS=v['vertical_tail']['area'],crew=a['crew_number'],fan=e['fan_diameter'],noise=a.get('noise_cumulative',0),noise_lim=a.get('noise_cumulative_limit',0))
print('OUT',json.dumps({k:(float(x) if not isinstance(x,(str,list)) else x) for k,x in out.items()}))
