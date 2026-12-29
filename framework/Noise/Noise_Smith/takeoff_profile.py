"""
MDOAirB

Description:
    - Trajetória de decolagem usada no cálculo de ruído

Reference:
    - 14 CFR Part 36, B36.7 (Anexo 16, volume I, 3.6.2): procedimento de referência

| Authors: Alejandro Rios
| Email: aarc.88@gmail.com
| Creation: January 2021
| Language  : Python 3.8 or >
| Aeronautical Institute of Technology - Airbus Brazil

"""
import numpy as np

from framework.Aerodynamics.aerodynamic_coefficients_ANN import aerodynamic_coefficients_ANN
from framework.Aerodynamics.drag_coefficient_flap import drag_coefficient_flap
from framework.Aerodynamics.drag_coefficient_landing_gear import drag_coefficient_landing_gear
from framework.Noise.Noise_Smith.noise_engine import M_TO_FT, ambient, engine_state

GRAVITY = 9.80665
KT_TO_MS = 0.514444
CUTBACK_MIN_ALTITUDE = 300.0    # [m], bimotores
CUTBACK_GRADIENT = 0.04         # com todos os motores
GEAR_RETRACTION_TIME = 8.0      # [s] depois de sair do chão
FLARE_LOAD_FACTOR = 1.10


def drag_coefficient(vehicle, CL, mach, altitude, flap_deflection, gear_down):
    """CD na configuração de decolagem ou pouso, com a mesma polar das restrições."""
    aircraft, wing = vehicle['aircraft'], vehicle['wing']
    CD_wing, _ = aerodynamic_coefficients_ANN(vehicle, altitude*M_TO_FT, mach, CL, 0, 0)
    CD = float(np.ravel(CD_wing)[0]) \
        + wing['friction_coefficient']*(aircraft['wetted_area'] - wing['wetted_area'])/wing['area'] \
        + drag_coefficient_flap(vehicle, flap_deflection)
    return CD + (sum(drag_coefficient_landing_gear(vehicle)) if gear_down else 0.0)


class TakeoffPerformance:
    """Forças na decolagem, tabeladas uma vez para integrar várias trajetórias."""

    def __init__(self, vehicle):
        aircraft, wing, noise = vehicle['aircraft'], vehicle['wing'], vehicle['noise']
        self.n_engines = aircraft['number_of_engines']
        self.weight = aircraft['maximum_takeoff_weight']*GRAVITY
        self.area = wing['area']
        self.flap = wing['flap_deflection_approach']    # a mesma do segundo segmento (B-61)
        self.mu = noise['runaway_parameters_mu_roll']
        rho0 = ambient(0)[2]
        stall = np.sqrt(2*self.weight/(rho0*self.area*aircraft['CL_maximum_takeoff']))
        self.rotation_speed = noise['takeoff_k1']*stall
        self.climb_speed = noise['takeoff_k2']*stall + 10*KT_TO_MS     # V2 + 10 kt

        self.altitudes, self.speeds = np.array([0.0, 2500.0]), np.linspace(0, self.climb_speed, 4)
        self.thrust_table = np.array([[self.n_engines*engine_state(h, v, 1.0, vehicle)['thrust']
                                       for v in self.speeds] for h in self.altitudes])
        c = ambient(0)[4]
        CL = 2*self.weight/(rho0*self.area*self.climb_speed**2)
        self.CL_table = np.linspace(0.3, 1.15*CL, 5)
        self.CD_clean, self.CD_gear = (np.array([
            drag_coefficient(vehicle, x, self.climb_speed/c, 0.0, self.flap, gear) for x in self.CL_table])
            for gear in (False, True))

    def thrust(self, altitude, speed):
        at_speed = [np.interp(speed, self.speeds, row) for row in self.thrust_table]
        return at_speed[0] + (at_speed[1] - at_speed[0])*altitude/self.altitudes[1]

    def drag(self, altitude, speed, lift, gear_down):
        q = 0.5*ambient(altitude)[2]*speed**2*self.area
        return q*np.interp(lift/q, self.CL_table, self.CD_gear if gear_down else self.CD_clean)

    def cutback_thrust(self, altitude):
        """O maior entre 4% de gradiente com todos os motores e voo nivelado com um parado."""
        drag = self.drag(altitude, self.climb_speed, self.weight, False)
        return max(drag + CUTBACK_GRADIENT*self.weight, drag*self.n_engines/(self.n_engines - 1))


def takeoff_profile(performance, max_distance, cutback_distance=None, dt=0.1):
    """
    Description:
        - Corrida, arredondamento e subida em V2 + 10 kt por massa pontual.
          B-73: na subida o ângulo saía de arctan(T/W), sem arrasto, e o avião
          passava pelo microfone a cerca de 1000 m.
    Inputs:
        - performance - TakeoffPerformance
        - max_distance - [m] desde o início da corrida
        - cutback_distance - onde reduzir a tração [m]; None = tração plena
    Outputs:
        - dict de vetores a cada 0,5 s: time, distance, altitude, speed, gamma [rad],
          thrust (total) [N], full_thrust [N], gear_down
    """
    p = performance
    m = p.weight/GRAVITY
    t = x = h = V = gamma = 0.0
    airborne_since = None
    rows, step = [], 0
    while x < max_distance and t < 600:
        full = p.thrust(h, V)
        cut = cutback_distance is not None and x >= cutback_distance and h >= CUTBACK_MIN_ALTITUDE
        thrust = min(full, p.cutback_thrust(h)) if cut else full
        gear = airborne_since is None or t - airborne_since < GEAR_RETRACTION_TIME
        if step % 5 == 0:
            rows.append((t, x, h, V, gamma, thrust, full, gear))
        if airborne_since is None:
            q = 0.5*ambient(0)[2]*V**2*p.area
            CL_ground = p.CL_table[0]
            drag = q*np.interp(CL_ground, p.CL_table, p.CD_gear)
            acceleration = (thrust - drag - p.mu*(p.weight - q*CL_ground))/m
            if acceleration <= 0:
                raise ValueError('tração insuficiente para decolar')
            if V >= p.rotation_speed:
                airborne_since = t
        else:
            excess = (thrust - p.drag(h, V, p.weight*np.cos(gamma), gear))/p.weight
            # enquanto acelera até V2 + 10 kt, metade do excesso vai para a subida
            target = np.arcsin(np.clip(excess*(1.0 if V >= p.climb_speed else 0.5), -0.5, 0.5))
            rate = GRAVITY*(FLARE_LOAD_FACTOR - 1)/V
            gamma += np.clip(target - gamma, -rate*dt, rate*dt)
            acceleration = 0.0 if V >= p.climb_speed else max(GRAVITY*(excess - np.sin(gamma)), 0.0)
        x += V*np.cos(gamma)*dt
        h += V*np.sin(gamma)*dt
        V = V + acceleration*dt
        t += dt
        step += 1
    names = ('time', 'distance', 'altitude', 'speed', 'gamma', 'thrust', 'full_thrust', 'gear_down')
    return dict(zip(names, np.array(rows, dtype=float).T))
